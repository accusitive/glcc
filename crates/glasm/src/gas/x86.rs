//! x86-64 GAS operands and AT&T-to-Intel instruction translation.

use super::GTok;
use super::cursor::GToks;
use super::labels::NumLabels;
use super::stmt::{EquDefs, RegAliases};
use crate::expr::{EvalCtx, Expr, RValue, SymLookup, SymbolVal};

struct NoSyms;
impl SymLookup for NoSyms {
    fn lookup(&self, _name: &str) -> Option<SymbolVal> {
        None
    }
}

/// A `.equ`-defined constant usable as a scale factor, if any.
fn equ_scale(equ_defs: &EquDefs, name: &str) -> Option<u8> {
    let k = equ_defs.get(name).and_then(const_eval)?;
    matches!(k, 1 | 2 | 4 | 8).then_some(k as u8)
}

/// Evaluates a pure-constant expression (for paren scale factors).
fn const_eval(e: &Expr) -> Option<i64> {
    let ctx = EvalCtx { cur_sect: 0, cur_off: 0, syms: &NoSyms, optimistic: false, unknown_hit: None };
    match e.eval(&ctx) {
        Ok(RValue::Const(v)) => Some(v),
        _ => None,
    }
}
use crate::insn::{DataItem, Operand, RawRm, Stmt, X86Insn, eaf, op};
use crate::regs;

/// The numbers GAS compares registers by (`%rsp == 4` in a macro
/// argument check).
pub fn gas_reg_number(name: &str) -> Option<i64> {
    let name = name.strip_suffix(['d', 'w', 'b']).filter(|_| name.len() > 3).unwrap_or(name);
    let n = match name {
        "rax" => 0,
        "rcx" => 1,
        "rdx" => 2,
        "rbx" => 3,
        "rsp" => 4,
        "rbp" => 5,
        "rsi" => 6,
        "rdi" => 7,
        other => other.strip_prefix('r')?.parse::<i64>().ok()?,
    };
    Some(n)
}

/// GAS low-byte spellings (`%axl` = %al with a forced REX prefix).
/// Returns the register id and whether a REX byte is forced.
fn gas_reg_alias(name: &str) -> Option<(usize, bool)> {
    let low = match name {
        "axl" => "al",
        "bxl" => "bl",
        "cxl" => "cl",
        "dxl" => "dl",
        _ => return None,
    };
    regs::lookup(low).map(|r| (r, true))
}

/// Actual register id for a `%`-prefixed GAS register name.
fn gas_reg(name: &str) -> Option<(usize, bool)> {
    gas_reg_alias(name).or_else(|| regs::lookup(name).map(|r| (r, false)))
}

/// Whether `name` is a 64-bit GPR spelling (`rax`, `r8`, `r15d`, ...).
fn is_gpr64_name(name: &str) -> bool {
    if matches!(name, "rax" | "rcx" | "rdx" | "rbx" | "rsp" | "rbp" | "rsi" | "rdi") {
        return true;
    }
    let Some(rest) = name.strip_prefix('r') else { return false };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    !digits.is_empty()
        && digits.parse::<u32>().is_ok_and(|n| (8..=15).contains(&n))
        && matches!(rest[digits.len()..].as_bytes(), [] | b"b" | b"w" | b"d")
}

/// Whether `name` is an MMX/SSE/AVX vector register spelling.
fn is_vector_name(name: &str) -> bool {
    ["mm", "xmm", "ymm", "zmm", "tmm"].iter().any(|p| {
        name.strip_prefix(p).is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
    })
}

/// Bare (noprefix) register recognition: a name counts as a register
/// only when it is valid in the current code size and `.arch`
/// restriction; otherwise GNU as reads it as a symbol (`mov eax, ax`
/// under `.arch i286` is a load from symbol `eax`). Returns the
/// register id and the forced-REX flag.
fn noprefix_reg(name: &str, bits: u8, arch: &str) -> Option<(usize, bool)> {
    let name = name.to_ascii_lowercase();
    // `%axl`-style spellings need 64-bit mode (the REX prefix).
    if let Some(res) = gas_reg_alias(&name) {
        return (bits == 64 && arch != "i286" && arch != "generic32").then_some(res);
    }
    if name == "st" {
        // Bare `st` is st(0), except where the arch has no x87
        // register names (i286, generic32).
        if arch == "i286" || arch == "generic32" {
            return None;
        }
        return regs::lookup("st0").map(|r| (r, false));
    }
    let is_tr = name.strip_prefix("tr").is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()));
    if is_tr {
        // Test registers are register names only under generic32.
        return (arch == "generic32").then(|| regs::lookup(&name).map(|r| (r, false))).flatten();
    }
    let id = regs::lookup(&name)?;
    match arch {
        "i286" => {
            const OK: &[&str] = &[
                "ax", "bx", "cx", "dx", "sp", "bp", "si", "di", "al", "ah", "bl", "bh", "cl", "ch", "dl", "dh", "es", "cs", "ss", "ds",
            ];
            OK.contains(&name.as_str()).then_some((id, false))
        }
        "generic32" => {
            let bad = is_gpr64_name(&name)
                || is_vector_name(&name)
                || name == "cr8"
                || matches!(name.as_str(), "spl" | "bpl" | "sil" | "dil")
                || name.starts_with("st")
                || (name.starts_with('k') && name[1..].bytes().all(|b| b.is_ascii_digit()) && name.len() > 1);
            (!bad).then_some((id, false))
        }
        _ => {
            if bits == 64 {
                Some((id, false))
            } else {
                let bad = is_gpr64_name(&name) || name == "cr8" || matches!(name.as_str(), "spl" | "bpl" | "sil" | "dil");
                (!bad).then_some((id, false))
            }
        }
    }
}

/// Whether a register is a 32-bit GPR (implies 32-bit addressing in
/// GAS when used as a base/index, with an `addr32` prefix).
fn is_gpr32(r: usize) -> bool {
    let f = regs::flags(r);
    f & op::BITS32 != 0 && f & op::BITS64 == 0
}

/// GAS explicit-REX prefix words: `rex`, `rex64`, `rex.wr`, ...
pub fn is_rex_prefix(word: &str) -> bool {
    word == "rex" || word == "rex64" || word == "rex32" || word == "rex8" || word == "rex16" || matches!(word, "rexx" | "rexy" | "rexz") || word.strip_prefix("rex.").is_some_and(|s| !s.is_empty() && s.chars().all(|c| "wrxb".contains(c)))
}

/// Far jump/call mnemonic forms (AT&T `ljmp`/`lcall` families).
pub(crate) fn is_far_mnemonic(word: &str) -> bool {
    matches!(word, "ljmp" | "ljmpw" | "ljmpl" | "ljmpq" | "lcall" | "lcallw" | "lcalll" | "lcallq")
}

/// Direct far offset field size: explicit w/l/q suffix wins; plain
/// forms follow the mode (2 in plain .code16, 4 otherwise,
/// including .code16gcc).
fn far_off_size(word: &str, bits: u8, gcc16: bool) -> u8 {
    match word {
        "ljmpw" | "lcallw" => 2,
        "ljmpl" | "ljmpq" | "lcalll" | "lcallq" => 4,
        // Plain ljmp is ptr16:16 in 16-bit code (even .code16gcc);
        // plain lcall is ptr16:32 there.
        "ljmp" => {
            if bits == 16 {
                2
            } else {
                4
            }
        }
        _ => {
            if bits == 16 && !gcc16 {
                2
            } else {
                4
            }
        }
    }
}

/// `ljmpl $seg, $off` / `lcall`: the direct far jump/call
/// `EA <off> <seg>`, emitted as raw data (the encoder has no
/// ptr16:N colon-operand form). Indirect forms reuse the ordinary
/// `jmp`/`call` parser with the FAR flag (`FF /5` / `FF /3`).
pub(crate) fn parse_ljmp(g: &[GTok], line_no: u32, lineno: usize, numlabels: &NumLabels, bits: u8, gcc16: bool, noprefix: bool, arch: &str, equ_defs: &EquDefs) -> Result<Vec<Stmt>, String> {
    let GTok::Ident(word) = &g[0] else {
        return Err("expected ljmp".into());
    };
    let is_call = word.starts_with("lcall");
    let off_size = far_off_size(word, bits, gcc16);
    let mut t = GToks { g: &g[1..], pos: 0 };
    if matches!(t.g.get(t.pos), Some(GTok::Star)) {
        let mut toks = vec![GTok::Ident(if is_call { "call".to_string() } else { "jmp".to_string() })];
        toks.extend_from_slice(&g[1..]);
        let mut stmt = parse_x86_insn(&toks, line_no, lineno, numlabels, &RegAliases::new(), noprefix, arch, bits, equ_defs)?;
        if let Stmt::Insn(crate::arch::Insn::X86(insn)) = &mut stmt {
            for operand in &mut insn.operands {
                operand.ty |= op::FAR;
                // The far pointer form follows the mnemonic suffix
                // (`ljmpl` is ptr32:16 even in .code16gcc).
                if bits == 16 {
                    operand.ty = operand.ty & !op::SIZE_MASK
                        | if off_size == 4 { op::BITS32 } else { op::BITS16 };
                }
            }
        }
        return Ok(vec![stmt]);
    }
    if matches!(t.g.get(t.pos), Some(GTok::Imm)) {
        t.bump();
    }
    let seg = t.expr(lineno, numlabels)?;
    if !t.eat_punct(",") {
        return Err("expected `,' between ljmp segment and offset".into());
    }
    if matches!(t.g.get(t.pos), Some(GTok::Imm)) {
        t.bump();
    }
    let off = t.expr(lineno, numlabels)?;
    let d = |size, e| Stmt::Data { size, items: vec![DataItem::Expr(e)], line: line_no };
    let mut out = Vec::new();
    // Operand-size prefix for the 32-bit-offset form in 16-bit code
    // (plain .code16 with an explicit `l` suffix, and .code16gcc
    // whose default is 32-bit operands with a 66-prefixed far form).
    if bits == 16 && off_size == 4 {
        out.push(d(1, Expr::Int(0x66)));
    }
    out.push(d(1, Expr::Int(if is_call { 0x9a } else { 0xea })));
    out.push(d(off_size, off));
    out.push(d(2, seg));
    Ok(out)
}

// ---------------------------------------------------------------------
// Instruction translation (AT&T -> internal Intel-shaped operands)
// ---------------------------------------------------------------------

struct GasInsn {
    /// nasm mnemonic.
    intel: &'static str,
    /// Append this immediate predicate (vcmp pseudo-ops), if any.
    cmp_imm: Option<i64>,
    /// Size bits (op::BITS*) applied to memory operands.
    mem_size: Option<u64>,
    /// Extra size applied to the first (source) operand of movzx/movsx.
    src_size: Option<u64>,
    /// x87 p-forms keep GAS operand order.
    keep_order: bool,
    /// `.s` suffix store-direction preference (-1), else 0.
    dir: i8,
    /// `.d8`/`.d32` displacement form forcer: 1 = disp8, 2 = disp32.
    disp_force: i8,
}

/// GAS compare pseudo-ops: `vcmp<pred>_<ps|pd|ss|sd|ph|sh>` maps to
/// the `vcmpXX` mnemonic plus its predicate immediate (0..=31).
fn cmp_pseudo(mn: &str) -> Option<(String, i64)> {
    let rest = mn.strip_prefix("vcmp")?;
    if rest.len() < 4 {
        return None;
    }
    // The type suffix attaches directly: `eq_oq` + `ph`.
    let (predpart, suf) = rest.split_at(rest.len() - 2);
    if !matches!(suf, "ps" | "pd" | "ss" | "sd" | "ph" | "sh") {
        return None;
    }
    let pred = predpart.strip_suffix('_').unwrap_or(predpart);
    let imm: i64 = match pred {
        "eq" => 0, "lt" => 1, "le" => 2, "unord" => 3,
        "neq" => 4, "nlt" => 5, "nle" => 6, "ord" => 7,
        "nge" => 9, "ngt" => 10, "false" => 11, "ge" => 13, "gt" => 14, "true" => 15,
        "eq_oq" => 0, "lt_os" => 1, "le_os" => 2, "unord_q" => 3,
        "neq_uq" => 4, "nlt_us" => 5, "nle_us" => 6, "ord_q" => 7,
        "eq_uq" => 8, "nge_us" => 9, "ngt_us" => 10, "false_oq" => 11,
        "neq_oq" => 12, "ge_os" => 13, "gt_os" => 14, "true_uq" => 15,
        "eq_os" => 16, "lt_oq" => 17, "le_oq" => 18, "unord_s" => 19,
        "neq_os" => 28, "nlt_uq" => 21, "nle_uq" => 22, "ord_s" => 23,
        "eq_us" => 24, "nge_uq" => 25, "ngt_uq" => 26, "false_os" => 27,
        "neq_us" => 20, "ge_oq" => 29, "gt_oq" => 30, "true_us" => 31,
        _ => return None,
    };
    Some((format!("vcmp{suf}"), imm))
}

/// GAS XOP `vpcom<pred>[u]<size>` pseudo-ops (`vpcomltb` =
/// `vpcomb $0, ...`): the predicate becomes an appended
/// immediate operand.
fn vpcom_pseudo(mn: &str) -> Option<(String, i64)> {
    let rest = mn.strip_prefix("vpcom")?;
    let size = rest.chars().last()?;
    if !matches!(size, 'b' | 'w' | 'd' | 'q') {
        return None;
    }
    let body = &rest[..rest.len() - 1];
    let (predpart, u) = match body.strip_suffix('u') {
        Some(p) => (p, true),
        None => (body, false),
    };
    let imm: i64 = match predpart {
        "lt" => 0,
        "le" => 1,
        "gt" => 2,
        "ge" => 3,
        "eq" => 4,
        "neq" => 5,
        "false" => 6,
        "true" => 7,
        _ => return None,
    };
    Some((format!("vpcom{}{}", if u { "u" } else { "" }, size as char), imm))
}

fn translate_mnemonic(mn: &str) -> Option<GasInsn> {
    fn insn(intel: &'static str, mem_size: Option<u64>, src_size: Option<u64>, keep_order: bool) -> Option<GasInsn> {
        Some(GasInsn {
            intel,
            cmp_imm: None,
            mem_size,
            src_size,
            keep_order,
            dir: 0,
            disp_force: 0,
        })
    }
    // Two-part forms: movzXY / movsXY (movzbl, movswq, ...), exactly
    // two size letters. Single suffixes (movsb/movsw/movsl/movsq
    // string ops) and table mnemonics sharing the prefix
    // (movsldup, movzxb) fall through.
    // GAS `clr` pseudo-instruction: xor the register with itself.
    if matches!(mn, "clr" | "clrb" | "clrw" | "clrl" | "clrq") {
        let mem_size = match mn {
            "clrb" => Some(op::BITS8),
            "clrw" => Some(op::BITS16),
            "clrl" => Some(op::BITS32),
            "clrq" => Some(op::BITS64),
            _ => None,
        };
        return insn("xor", mem_size, None, false);
    }
    // Single-suffix movz forms (movzb, movzw, movzl, movzq): the
    // suffix sizes the source; the destination register carries its
    // own size. (No string-op meaning, unlike movsb.)
    if let Some(src) = match mn {
        "movzb" => Some(op::BITS8),
        "movzw" => Some(op::BITS16),
        "movzl" => Some(op::BITS32),
        "movzq" => Some(op::BITS64),
        _ => None,
    } && crate::parse::opcode_index(mn).is_none()
    {
        return insn("movzx", None, Some(src), false);
    }
    let two_suffix = |rest: &str| {
        rest.len() == 2 && rest.bytes().all(|b| matches!(b, b'b' | b'w' | b'l' | b'q'))
    };
    if let Some(rest) = mn.strip_prefix("movz") {
        if two_suffix(rest) {
            let (src, dst) = parse_two_suffixes(rest);
            return insn("movzx", Some(dst), Some(src), false);
        }
    }
    if let Some(rest) = mn.strip_prefix("movs") {
        if two_suffix(rest) {
            let (src, dst) = parse_two_suffixes(rest);
            return insn("movsx", Some(dst), Some(src), false);
        }
    }
    // WAITPKG spelled three-operand forms (`umwait %edi,%edx,%eax`)
    // are written in template order already.
    if matches!(mn, "umwait" | "tpause") {
        return insn(leak(mn), None, None, true);
    }
    const SPECIAL: &[(&str, &str)] = &[
        ("movslq", "movsxd"),
        ("cltq", "cdqe"),
        ("cltd", "cdq"),
        ("cqto", "cqo"),
        ("cwtl", "cwde"),
        ("cbtw", "cbw"),
        ("lret", "retf"),
        ("lretw", "retfw"),
        ("lretl", "retfd"),
        ("lretq", "retfq"),
        // GAS spells 32-bit string instructions with `l`, nasm with `d`.
        ("movsl", "movsd"),
        ("insl", "insd"),
        ("outsl", "outsd"),
        ("stosl", "stosd"),
        ("lodsl", "lodsd"),
        ("cmpsl", "cmpsd"),
        ("scasl", "scasd"),
        // Bare string ops default to the dword form in GAS.
        ("movs", "movsd"),
        ("ins", "insd"),
        ("outs", "outsd"),
        ("stos", "stosd"),
        ("lods", "lodsd"),
        ("cmps", "cmpsd"),
        ("scas", "scasd"),
    ];
    for (gas, intel) in SPECIAL {
        if mn == *gas {
            return insn(intel, None, None, false);
        }
    }
    // Far returns and interrupts have no operands, so their operand-size
    // suffix is part of the mnemonic (iretq/retfq need the table's REX.W);
    // stripping it would turn `iretq` into plain `iret`.
    const SIZED_NO_OPERAND: &[&str] = &["iret", "iretw", "iretd", "iretq", "retf", "retfw", "retfd", "retfq"];
    if SIZED_NO_OPERAND.contains(&mn) && crate::parse::opcode_index(mn).is_some() {
        return insn(leak(mn), None, None, false);
    }
    // x87 memory forms carry GAS size suffixes whose meaning is not the
    // generic b/w/l/q one: `fldl` loads a 64-bit double (not a 32-bit
    // dword), `fldt` an 80-bit extended value, and the integer forms
    // (`fild`/`fist`/`fistp`) use s/l/q for 16/32/64 bits.
    if let Some((base, size)) = x87_size_suffix(mn) {
        return insn(leak(base), Some(size), None, false);
    }
    // GAS vcmp pseudo-ops (`vcmpeq_oqpd` = `vcmppd $0, ...`): the
    // predicate becomes an appended immediate operand.
    if let Some((base, pred)) = cmp_pseudo(mn) {
        return Some(GasInsn {
            intel: leak(&base),
            cmp_imm: Some(pred),
            mem_size: None,
            src_size: None,
            keep_order: false,
            dir: 0,
            disp_force: 0,
        });
    }
    if let Some((base, pred)) = vpcom_pseudo(mn) {
        return Some(GasInsn {
            intel: leak(&base),
            cmp_imm: Some(pred),
            mem_size: None,
            src_size: None,
            keep_order: false,
            dir: 0,
            disp_force: 0,
        });
    }
    // Sized shift/rotate forms (shlq, shrw, ...): the table has
    // sized alias mnemonics, but GAS sizing must reach the memory
    // operand and the one-operand form is keyed on the base name.
    if let Some((base, size)) = strip_size_suffix(mn)
        && SHIFT_MNEMONICS.contains(&base)
    {
        return insn(leak(base), Some(size), None, false);
    }
    // A full table hit wins over suffix stripping (vpandnq, vpsrldq,
    // pextrw are their own mnemonics); the encoder retries the
    // stripped base when the full form's templates don't match
    // (addq, integer movq).
    if crate::parse::opcode_index(mn).is_some() {
        // Integer sized forms keep their suffix as the memory
        // operand size (`movq $1,mem` is the imm32 form, not imm8;
        // `addq $0,mem` is the 64-bit form, not the 8-bit one).
        let mem_size = match mn {
            "movb" | "addb" | "adcb" | "andb" | "cmpb" | "orb" | "sbbb" | "subb" | "xorb" | "testb" | "incb" | "decb" | "negb" | "notb" => Some(op::BITS8),
            "movw" | "addw" | "adcw" | "andw" | "cmpw" | "orw" | "sbbw" | "subw" | "xorw" | "testw" | "incw" | "decw" | "negw" | "notw" => Some(op::BITS16),
            "movl" | "addl" | "adcl" | "andl" | "cmpl" | "orl" | "sbbl" | "subl" | "xorl" | "testl" | "incl" | "decl" | "negl" | "notl" => Some(op::BITS32),
            "movd" => Some(op::BITS32),
            // Plain movsx/movzx size a memory source as a byte.
            "movsx" | "movzx" => Some(op::BITS8),
            "movq" | "addq" | "adcq" | "andq" | "cmpq" | "orq" | "sbbq" | "subq" | "xorq" | "testq" | "incq" | "decq" | "negq" | "notq" => Some(op::BITS64),
            _ => None,
        };
        return insn(leak(mn), mem_size, None, false);
    }
    // vbitrevb/w/d/q are their own mnemonics; the last letter is not
    // a GAS size suffix and must not size the memory operand.
    if mn.starts_with("vbitrev") && matches!(mn.as_bytes().last(), Some(b'b' | b'w' | b'd' | b'q')) {
        return insn("vbitrev", None, None, false);
    }
    // `q` here sizes the GPR destination (cvtss2siq) or is REX.W
    // (pcmpestriq), never the memory source operand.
    if let Some(base) = mn.strip_suffix('q')
        && (base.ends_with("2si") || matches!(base, "pcmpestri" | "pcmpestrm" | "pcmpistri" | "pcmpistrm"))
        && crate::parse::opcode_index(base).is_some()
    {
        return insn(leak(base), None, None, false);
    }
    if let Some((base, size)) = strip_size_suffix(mn) {
        if crate::parse::opcode_index(base).is_some() {
            let keep = false;
            return insn(leak(base), Some(size), None, keep);
        }
    }
    // `.d8`/`.d32` suffix: force the displacement encoding form.
    {
        let (base, force) = match mn.strip_suffix(".d8") {
            Some(b) => (b, 1),
            None => match mn.strip_suffix(".d32") {
                Some(b) => (b, 2),
                None => ("", 0),
            },
        };
        if force != 0 && crate::parse::opcode_index(base).is_some() {
            return Some(GasInsn {
                intel: leak(base),
                cmp_imm: None,
                mem_size: None,
                src_size: None,
                keep_order: false,
                dir: 0,
                disp_force: force,
            });
        }
    }
    // `.s` suffix: store-direction preference for bidirectional forms.
    if let Some(base) = mn.strip_suffix(".s") {
        if crate::parse::opcode_index(base).is_some() {
            return Some(GasInsn {
                intel: leak(&base),
                cmp_imm: None,
                mem_size: None,
                src_size: None,
                keep_order: false,
                dir: -1,
                disp_force: 0,
            });
        }
        // Sized base (`addl.s`): strip the size suffix too.
        if let Some((sbase, size)) = strip_size_suffix(base)
            && crate::parse::opcode_index(sbase).is_some()
        {
            return Some(GasInsn {
                intel: leak(sbase),
                cmp_imm: None,
                mem_size: Some(size),
                src_size: None,
                keep_order: false,
                dir: -1,
                disp_force: 0,
            });
        }
    }
    // Vector-length suffixes (vfpclasspdz, vcvtqq2psx): size the
    // memory operand; register operands carry their own length.
    if let Some((base, size)) = match mn.as_bytes().last() {
        Some(b'z') => Some((&mn[..mn.len() - 1], op::BITS512)),
        Some(b'y') => Some((&mn[..mn.len() - 1], op::BITS256)),
        Some(b'x') => Some((&mn[..mn.len() - 1], op::BITS128)),
        _ => None,
    } && crate::parse::opcode_index(base).is_some()
    {
        return insn(leak(base), Some(size), None, false);
    }
    None
}

fn leak(mn: &str) -> &'static str {
    Box::leak(mn.to_string().into_boxed_str())
}

/// movz/movs two-suffix decode: returns (src bits, dst bits).
fn parse_two_suffixes(rest: &str) -> (u64, u64) {
    let bits = |c: char| match c {
        'b' => op::BITS8,
        'w' => op::BITS16,
        'l' => op::BITS32,
        _ => op::BITS64,
    };
    let mut it = rest.chars();
    let src = it.next().map(bits).unwrap_or(op::BITS8);
    let dst = it.next().map(bits).unwrap_or(op::BITS64);
    (src, dst)
}

/// x87 memory-form suffix decode. Float forms use `s`/`l`/`t` for
/// 32/64/80 bits; integer forms use `s`/`l`/`q` for 16/32/64 bits.
fn x87_size_suffix(mn: &str) -> Option<(&str, u64)> {
    // `fisttpll` is the 64-bit form (like `fisttpq`).
    if let Some(base) = mn.strip_suffix("ll")
        && base == "fisttp"
        && crate::parse::opcode_index(base).is_some()
    {
        return Some((base, op::BITS64));
    }
    let (base, suffix) = mn.split_at(mn.len().checked_sub(1)?);
    let integer = matches!(
        base,
        "fild" | "fist" | "fistp" | "fisttp" | "fiadd" | "fisub" | "fisubr" | "fimul" | "fidiv" | "fidivr" | "ficom" | "ficomp"
    );
    let float_form = matches!(
        base,
        "fld" | "fst" | "fstp" | "fadd" | "fsub" | "fsubr" | "fmul" | "fdiv" | "fdivr" | "fcom" | "fcomp"
    );
    let size = match (suffix, integer, float_form) {
        ("s", true, _) => op::BITS16,
        ("l", true, _) => op::BITS32,
        ("q", true, _) => op::BITS64,
        ("s", false, true) => op::BITS32,
        ("l", false, true) => op::BITS64,
        ("t", false, true) => op::BITS80,
        _ => return None,
    };
    crate::parse::opcode_index(base).map(|_| (base, size))
}

fn strip_size_suffix(mn: &str) -> Option<(&str, u64)> {
    let (base, size) = match mn.as_bytes().last()? {
        b'b' => (&mn[..mn.len() - 1], op::BITS8),
        b'w' => (&mn[..mn.len() - 1], op::BITS16),
        b'l' => (&mn[..mn.len() - 1], op::BITS32),
        b'q' => (&mn[..mn.len() - 1], op::BITS64),
        _ => return None,
    };
    Some((base, size))
}

/// Instructions whose GPR operand is 32-bit even when spelled with a
/// 64-bit register in GAS (`extractps $0,%xmm0,%rcx` encodes %ecx
/// with no REX.W; see rexw.s).
const REXW_IGNORED: &[&str] = &[
    "extractps", "movmskpd", "movmskps", "pextrb", "pextrw", "pinsrb", "pinsrw", "pmovmskb",
    "vextractps", "vmovmskpd", "vmovmskps", "vpextrb", "vpextrw", "vpinsrb", "vpinsrw", "vpmovmskb",
];

/// Truncates 64-bit GPR register operands to 32-bit for the
/// REX.W-ignored instructions above.
fn downgrade_gpr64(operands: &mut [Operand], intel: &str) {
    if !REXW_IGNORED.contains(&intel) {
        return;
    }
    for o in operands.iter_mut() {
        if o.basereg >= 0 && o.indexreg < 0 && o.disp.is_none() && o.imm.is_none()
            && o.ty & op::REG_CLASS_GPR != 0 && o.ty & op::BITS64 != 0
        {
            o.ty = o.ty & !op::BITS64 | op::BITS32;
        }
    }
}

fn is_branch_mnemonic(intel: &str) -> bool {
    if matches!(intel, "jmp" | "call" | "loop" | "loope" | "loopne" | "loopq" | "loopeq" | "loopneq" | "jcxz" | "jecxz" | "jrcxz" | "xbegin") {
        return true;
    }
    // Conditional branches: jcc (jne, jb, ...) but not jmpq-style names.
    intel.len() <= 3 && intel.starts_with('j') && crate::parse::opcode_index(intel).is_some()
}

/// Register names usable as `%seg:` memory-operand overrides.
const SEG_REGS: [&str; 6] = ["es", "cs", "ss", "ds", "fs", "gs"];

/// String instructions: GAS accepts explicitly spelled implicit
/// operands (memory, plus %dx for ins/outs) and encodes the plain
/// string form.
const STRING_OPS: &[&str] = &[
    "movsb", "movsw", "movsd", "movsq", "cmpsb", "cmpsw", "cmpsd", "cmpsq", "lodsb", "lodsw", "lodsd", "lodsq", "stosb", "stosw",
    "stosd", "stosq", "scasb", "scasw", "scasd", "scasq", "insb", "insw", "insd", "insq", "outsb", "outsw", "outsd", "outsq",
    "movs", "cmps", "lods", "stos", "scas", "ins", "outs", "xlat", "xlatb",
];

/// Segment prefix names to keep from spelled string operands
/// (Intel operand order): an override matching the operand's
/// implicit role segment (ES for the destination, DS for the
/// source, roles identified by the SI/DI base register) is
/// redundant and dropped; others ride on the instruction.
fn string_seg_names(intel: &str, operands: &[Operand]) -> Vec<String> {
    let mut out = Vec::new();
    for (i, o) in operands.iter().enumerate() {
        if o.seg < 0 {
            continue;
        }
        let name = regs::info(o.seg as usize).name;
        let role_dest = if o.basereg >= 0 {
            regs::val(o.basereg as usize) == 7
        } else if o.indexreg >= 0 {
            regs::val(o.indexreg as usize) == 7
        } else {
            // Position in Intel order: movs/cmps dest first, the
            // single-operand forms are dest for stos/scas/ins and
            // source for lods/outs.
            i == 0 && (intel.starts_with("movs") || intel.starts_with("cmps") || intel.starts_with("stos") || intel.starts_with("scas") || intel.starts_with("ins"))
        };
        let drop = (role_dest && name == "es") || (!role_dest && name == "ds");
        if !drop {
            out.push(name.to_string());
        }
    }
    out
}

/// Prefix adjustments when spelled string operands are dropped:
/// kept segment overrides, the operand-size prefixes (which do
/// not apply), and an addr16 prefix when a spelled operand used
/// 16-bit registers in 32-bit code.
fn string_drop_prefixes(intel: &str, operands: &[Operand], bits: u8, prefixes: &mut Vec<String>) {
    prefixes.retain(|p| p != "data16" && p != "data32");
    for s in string_seg_names(intel, operands) {
        if !prefixes.contains(&s) {
            prefixes.push(s);
        }
    }
    if bits == 32 {
        let has16 = operands.iter().any(|o| {
            [o.basereg, o.indexreg].iter().any(|&r| {
                r >= 0
                    && regs::flags(r as usize) & op::REG_CLASS_GPR != 0
                    && regs::flags(r as usize) & op::BITS16 != 0
                    && regs::flags(r as usize) & op::BITS32 == 0
            })
        });
        if has16 && !prefixes.iter().any(|p| p == "addr16" || p == "addr32") {
            prefixes.push("addr16".to_string());
        }
    }
}

/// Bare string ops (`cmps`, `movs`, ...) encode as the dword form
/// with no operand-size prefix in any mode (GNU quirk the table's
/// o32 bytecode does not reproduce in .code16). Returns the full
/// byte sequence for zero/spelled-memory operands, else None.
fn bare_string_bytes(
    mn: &str,
    operands: &[Operand],
    bits: u8,
    prefixes: &[String],
    seg_prefix: i32,
    intel_name: &str,
) -> Option<Vec<u8>> {
    let opcode: u8 = match mn {
        "movs" => 0xa5,
        "cmps" => 0xa7,
        "lods" => 0xad,
        "stos" => 0xab,
        "scas" => 0xaf,
        "ins" => 0x6d,
        "outs" => 0x6f,
        _ => return None,
    };
    if !operands.iter().all(|o| o.disp.is_some() || is_dx_reg(o)) {
        return None;
    }
    let seg_byte = |name: &str| match name {
        "es" => 0x26,
        "cs" => 0x2e,
        "ss" => 0x36,
        "ds" => 0x3e,
        "fs" => 0x64,
        _ => 0x65,
    };
    let mut out = Vec::new();
    if prefixes.iter().any(|p| matches!(p.as_str(), "rep" | "repe" | "repz")) {
        out.push(0xf3);
    } else if prefixes.iter().any(|p| matches!(p.as_str(), "repne" | "repnz")) {
        out.push(0xf2);
    }
    if operands.is_empty() && seg_prefix >= 0 {
        out.push(seg_byte(regs::info(seg_prefix as usize).name));
    }
    for s in string_seg_names(intel_name, operands) {
        out.push(seg_byte(&s));
    }
    let addr16_needed = bits == 32
        && operands.iter().any(|o| {
            [o.basereg, o.indexreg].iter().any(|&r| {
                r >= 0
                    && regs::flags(r as usize) & op::REG_CLASS_GPR != 0
                    && regs::flags(r as usize) & op::BITS16 != 0
                    && regs::flags(r as usize) & op::BITS32 == 0
            })
        });
    if prefixes.iter().any(|p| p == "addr32") || addr16_needed {
        out.push(0x67);
    }
    out.push(opcode);
    Some(out)
}

fn is_dx_reg(o: &Operand) -> bool {
    o.basereg >= 0
        && o.disp.is_none()
        && o.imm.is_none()
        && regs::val(o.basereg as usize) == 2
        && regs::flags(o.basereg as usize) & op::BITS16 != 0
}

/// Shift/rotate mnemonics accepting the one-operand (shift by one)
/// form in GAS.
const SHIFT_MNEMONICS: [&str; 8] = ["shl", "shr", "sal", "sar", "rol", "ror", "rcl", "rcr"];

/// GAS x87 arithmetic register translation: the two-operand forms
/// pick the D8/DC/DE row from the operand registers (and the
/// no-operand form is the pop form on st(1)), which the table
/// templates do not reproduce from operand classes alone.
fn x87_arith_bytes(mn: &str, ops: &[Operand]) -> Option<Vec<u8>> {
    let (base, pop) = match mn.strip_suffix('p') {
        Some(b) if matches!(b, "fadd" | "fmul" | "fsub" | "fsubr" | "fdiv" | "fdivr") => (b, true),
        _ => (mn, false),
    };
    let regfield: u8 = match base {
        "fadd" => 0,
        "fmul" => 1,
        "fsub" => 4,
        "fsubr" => 5,
        "fdiv" => 6,
        "fdivr" => 7,
        _ => return None,
    };
    let st_index = |o: &Operand| -> Option<u8> {
        if o.basereg >= 0
            && o.disp.is_none()
            && o.imm.is_none()
            && o.indexreg < 0
            && regs::flags(o.basereg as usize) & op::REG_CLASS_FPUREG != 0
        {
            Some((regs::val(o.basereg as usize) & 7) as u8)
        } else {
            None
        }
    };
    let mut idxs: Vec<u8> = Vec::with_capacity(ops.len());
    for o in ops {
        idxs.push(st_index(o)?);
    }
    let byte = |opcode: u8, i: u8| -> Vec<u8> { vec![opcode, 0xc0 | (regfield << 3) | i] };
    Some(match idxs.as_slice() {
        [] => byte(0xde, 1),
        [i] => byte(if pop { 0xde } else { 0xd8 }, *i),
        [src, dst] => {
            if pop {
                byte(0xde, *dst)
            } else if *dst == 0 {
                byte(0xd8, *src)
            } else if *src == 0 {
                byte(0xdc, *dst)
            } else {
                return None;
            }
        }
        _ => return None,
    })
}

/// A statement consisting only of prefix words emits just the
/// prefix bytes (`rex` alone on a line is a lone REX byte).
fn lone_prefix_bytes(prefixes: &[String], seg_prefix: i32) -> Option<Vec<u8>> {
    if prefixes.is_empty() && seg_prefix < 0 {
        return None;
    }
    let mut out = Vec::new();
    if seg_prefix >= 0 {
        out.push(match regs::val(seg_prefix as usize) {
            0 => 0x26,
            1 => 0x2e,
            2 => 0x36,
            3 => 0x3e,
            4 => 0x64,
            _ => 0x65,
        });
    }
    for p in prefixes {
        out.push(match p.as_str() {
            "lock" => 0xf0,
            "rep" | "repe" | "repz" => 0xf3,
            "repne" | "repnz" | "bnd" => 0xf2,
            "xacquire" => 0xf2,
            "xrelease" => 0xf3,
            "data16" | "data32" => 0x66,
            "addr32" | "addr16" => 0x67,
            "notrack" => 0x3e,
            w if is_rex_prefix(w) => 0x40 | rex_word_bits(w) as u8,
            _ => return None,
        });
    }
    Some(out)
}

/// REX bits (W/R/X/B as low-nibble values) named by a GAS rex word.
fn rex_word_bits(word: &str) -> u32 {
    if word == "rex64" {
        return 8;
    }
    if word == "rexx" {
        return 4;
    }
    if word == "rexy" {
        return 2;
    }
    if word == "rexz" {
        return 1;
    }
    let mut bits = 0;
    if let Some(suffix) = word.strip_prefix("rex.") {
        for c in suffix.chars() {
            bits |= match c {
                'w' => 8,
                'r' => 4,
                'x' => 2,
                _ => 1,
            };
        }
    }
    bits
}

/// No-operand instructions missing from the NASM table (VIA/Zhaoxin
/// PadLock and GMI, 287 setpm forms, AMD TLBSYNC/PVALIDATE/OSPKE):
/// fixed encodings verified against GNU as. A `rep` prefix adds F3
/// when the base encoding lacks it.
fn manual_noop_bytes(mn: &str, prefixes: &[String], seg_prefix: i32) -> Option<Vec<u8>> {
    let base: &[u8] = match mn {
        "xstorerng" | "xstore" => &[0x0f, 0xa7, 0xc0],
        "xcryptecb" => &[0xf3, 0x0f, 0xa7, 0xc8],
        "xcryptcbc" => &[0xf3, 0x0f, 0xa7, 0xd0],
        "xcryptcfb" => &[0xf3, 0x0f, 0xa7, 0xe0],
        "xcryptofb" => &[0xf3, 0x0f, 0xa7, 0xe8],
        "montmul" => &[0xf3, 0x0f, 0xa6, 0xc0],
        "xsha1" => &[0xf3, 0x0f, 0xa6, 0xc8],
        "xsha256" => &[0xf3, 0x0f, 0xa6, 0xd0],
        "xsha384" => &[0xf3, 0x0f, 0xa6, 0xd8],
        "xsha512" => &[0xf3, 0x0f, 0xa6, 0xe0],
        "montmul2" => &[0xf3, 0x0f, 0xa6, 0xf0],
        "xmodexp" => &[0xf3, 0x0f, 0xa6, 0xf8],
        "xrng2" => &[0xf3, 0x0f, 0xa7, 0xf8],
        "sm2" => &[0xf2, 0x0f, 0xa6, 0xc0],
        "sm3" => &[0xf3, 0x0f, 0xa6, 0xe8],
        "sm4" => &[0xf3, 0x0f, 0xa7, 0xf0],
        "fnsetpm" => &[0xdb, 0xe4],
        "frstpm" => &[0xdb, 0xe5],
        "fsetpm" => &[0x9b, 0xdb, 0xe4],
        "tlbsync" => &[0x0f, 0x01, 0xff],
        "invlpgb" => &[0x0f, 0x01, 0xfe],
        "tdcall" => &[0x66, 0x0f, 0x01, 0xcc],
        "seamret" => &[0x66, 0x0f, 0x01, 0xcd],
        "seamops" => &[0x66, 0x0f, 0x01, 0xce],
        "seamcall" => &[0x66, 0x0f, 0x01, 0xcf],
        "pvalidate" => &[0xf2, 0x0f, 0x01, 0xff],
        "rdpkru" => &[0x0f, 0x01, 0xee],
        "wrpkru" => &[0x0f, 0x01, 0xef],
        "mcommit" => &[0xf3, 0x0f, 0x01, 0xfa],
        "psmash" => &[0xf3, 0x0f, 0x01, 0xff],
        "rdpru" => &[0x0f, 0x01, 0xfd],
        "rmpupdate" => &[0xf2, 0x0f, 0x01, 0xfe],
        "rmpadjust" => &[0xf3, 0x0f, 0x01, 0xfe],
        _ => return None,
    };
    let mut out = Vec::new();
    if seg_prefix >= 0 {
        out.push(match regs::val(seg_prefix as usize) {
            0 => 0x26,
            1 => 0x2e,
            2 => 0x36,
            3 => 0x3e,
            4 => 0x64,
            _ => 0x65,
        });
    }
    if prefixes.iter().any(|p| matches!(p.as_str(), "rep" | "repe" | "repz")) && base.first() != Some(&0xf3) {
        out.push(0xf3);
    }
    out.extend_from_slice(base);
    Some(out)
}

/// APX `setzu<cc> r8`: EVEX prefix with opcode 0x40+cc and the
/// ZU bit set (verified against GNU as).
fn manual_setzu_bytes(mn: &str, toks: &[GTok], prefixes: &[String]) -> Option<Vec<u8>> {
    let cc: u8 = match mn.strip_prefix("setzu")? {
        "o" => 0,
        "no" => 1,
        "b" => 2,
        "ae" => 3,
        "e" => 4,
        "ne" => 5,
        "be" => 6,
        "a" => 7,
        "s" => 8,
        "ns" => 9,
        "p" => 10,
        "np" => 11,
        "l" => 12,
        "ge" => 13,
        "le" => 14,
        "g" => 15,
        _ => return None,
    };
    let name = match toks {
        [GTok::Reg(n)] => n.as_str(),
        [GTok::Ident(n)] => n.as_str(),
        _ => return None,
    };
    let v = regs::val(regs::lookup(name)?);
    let w = prefixes.iter().any(|p| p == "rex.w" || p == "rex64");
    Some(setzu_bytes(cc, v, w))
}

fn setzu_bytes(cc: u8, v: i32, w: bool) -> Vec<u8> {
    let mut p0 = 0xf4u8;
    if v & 8 != 0 {
        p0 &= !0x20;
    }
    if v & 16 != 0 {
        p0 |= 0x08;
    }
    vec![0x62, p0, 0x7f | if w { 0x80 } else { 0 }, 0x18, 0x40 + cc, 0xc0 | ((v as u8) & 7)]
}

/// Plain `setcc` with a 32/64-bit register operand promotes to
/// the APX EVEX setzu form in GNU as (W from the operand size).
fn manual_setcc_promoted(mn: &str, toks: &[GTok]) -> Option<Vec<u8>> {
    let cc: u8 = match mn.strip_prefix("set")? {
        "o" => 0,
        "no" => 1,
        "b" | "c" => 2,
        "ae" | "nb" | "nc" => 3,
        "e" | "z" => 4,
        "ne" | "nz" => 5,
        "be" | "na" => 6,
        "a" | "nbe" => 7,
        "s" => 8,
        "ns" => 9,
        "p" | "pe" => 10,
        "np" | "po" => 11,
        "l" | "nge" => 12,
        "ge" | "nl" => 13,
        "le" | "ng" => 14,
        "g" | "nle" => 15,
        _ => return None,
    };
    let name = match toks {
        [GTok::Reg(n)] => n.as_str(),
        [GTok::Ident(n)] => n.as_str(),
        _ => return None,
    };
    let r = regs::lookup(name)?;
    let f = regs::flags(r);
    let w = if f & op::BITS64 != 0 {
        true
    } else if f & op::BITS32 != 0 {
        false
    } else {
        return None;
    };
    Some(setzu_bytes(cc, regs::val(r), w))
}

/// VPERMIL2PS/PD manual encoding (VEX.66.0F3A 48/49 /r ib);
/// operands in template order [dest, src1, srcB, srcA, imm].
fn vpermil2_stmt(mn: &str, operands: &[Operand], line_no: u32) -> Result<Stmt, String> {
    let bad = || format!("operand type mismatch for `{mn}'");
    if operands.len() != 5 {
        return Err(bad());
    }
    let regv = |o: &Operand| -> Option<i32> {
        if o.basereg >= 0 && o.disp.is_none() && o.imm.is_none() {
            Some(regs::val(o.basereg as usize))
        } else {
            None
        }
    };
    let dest = regv(&operands[0]).ok_or_else(bad)?;
    let vvvv = regv(&operands[1]).ok_or_else(bad)?;
    let immv = operands[4].imm.as_ref().and_then(const_eval).ok_or_else(bad)?;
    // The r/m operand is the memory one when either middle
    // operand is memory; the other packs into imm8[7:4]. The
    // memory-first written form also sets VEX.W.
    let mem_first = operands[3].disp.is_some() && regv(&operands[2]).is_some();
    let (rmop, packop) = if mem_first {
        (&operands[3], &operands[2])
    } else {
        (&operands[2], &operands[3])
    };
    let pack = regv(packop).ok_or_else(bad)?;
    let rm = if regv(rmop).is_some() {
        RawRm::Reg(rmop.basereg)
    } else if rmop.disp.is_some() {
        RawRm::Mem {
            base: (rmop.basereg >= 0).then_some(rmop.basereg),
            index: (rmop.indexreg >= 0).then_some(rmop.indexreg),
            scale: if rmop.scale == 0 { 1 } else { rmop.scale },
            disp: rmop.disp.clone().unwrap_or(Expr::Int(0)),
            rel: rmop.eaflags & eaf::REL != 0,
            force_sib: rmop.eaflags & eaf::SIB != 0,
        }
    } else {
        return Err(bad());
    };
    let (base_val, index_val) = match &rm {
        RawRm::Mem { base, index, .. } => (
            base.map_or(0, |id| regs::val(id as usize)),
            index.map_or(0, |id| regs::val(id as usize)),
        ),
        RawRm::Reg(id) => (regs::val(*id as usize), 0),
    };
    let mut b1 = 0x03u8; // m-mmmm = 0F3A
    if dest & 8 == 0 {
        b1 |= 0x80;
    }
    if index_val & 8 == 0 {
        b1 |= 0x40;
    }
    if base_val & 8 == 0 {
        b1 |= 0x20;
    }
    let lbit = if regs::flags(operands[0].basereg as usize) & op::REG_CLASS_RM_YMM != 0 {
        0x04
    } else {
        0
    };
    let b2 = (((!vvvv) & 0xF) as u8) << 3 | lbit | 0x01 | if mem_first { 0x80 } else { 0 };
    let mut prefix = Vec::new();
    // 32-bit base/index registers take the 67 prefix in 64-bit code.
    let addr32 = [rmop.basereg, rmop.indexreg].iter().any(|&r| {
        r >= 0
            && regs::flags(r as usize) & op::REG_CLASS_GPR != 0
            && regs::flags(r as usize) & op::BITS32 != 0
            && regs::flags(r as usize) & op::BITS64 == 0
    });
    if rmop.seg >= 0 {
        prefix.push(match regs::val(rmop.seg as usize) {
            0 => 0x26,
            1 => 0x2e,
            2 => 0x36,
            3 => 0x3e,
            4 => 0x64,
            _ => 0x65,
        });
    }
    if addr32 {
        prefix.push(0x67);
    }
    prefix.extend_from_slice(&[0xc4, b1, b2]);
    Ok(Stmt::InsnRaw {
        prefix,
        opcode: vec![if mn == "vpermil2ps" { 0x48 } else { 0x49 }],
        reg_field: (dest & 7) as u8,
        rm: Some(rm),
        imm: vec![(Expr::Int((((pack & 0xF) as i64) << 4) | (immv & 0xF)), Some(1))],
        disp_shift: 0,
        force_disp8: false,
        force_disp32: false,
        line: line_no,
    })
}

/// Manual EVEX encodings for AVX10.2 VMOVRS<sz> loads and the
/// saturating VCVT<src>2I<bs> family (P0 low bits = promoted
/// map 5, opcode 6F/68-6B); operands are [dest, src] in
/// template order (AT&T already reversed by the caller).
fn manual_evex_params(mn: &str) -> Option<(u8, Option<bool>, u8, Option<u32>)> {
    if let Some(sz) = mn.strip_prefix("vmovrs") {
        return Some(match sz {
            "b" => (3, Some(false), 0x6f, None),
            "w" => (3, Some(true), 0x6f, None),
            "d" => (2, Some(false), 0x6f, None),
            "q" => (2, Some(true), 0x6f, None),
            _ => return None,
        });
    }
    if !mn.starts_with("vcvt") {
        return None;
    }
    let rest = &mn["vcvt".len()..];
    let (rest, tt) = match rest.strip_prefix('t') {
        Some(r) => (r, true),
        None => (rest, false),
    };
    // Scalar saturating forms (`vcvttsd2sis`): W follows the GPR
    // destination, disp8 scaling is the element size.
    if let Some((r, pp, shift)) = rest
        .strip_prefix("sd2")
        .map(|r| (r, 3u8, 3u32))
        .or_else(|| rest.strip_prefix("ss2").map(|r| (r, 2u8, 2u32)))
    {
        let unsigned = r.starts_with('u');
        let tail = if unsigned { &r[1..] } else { r };
        if tail != "sis" || !tt {
            return None;
        }
        let opcode = if unsigned { 0x6c } else { 0x6d };
        return Some((pp, None, opcode, Some(shift)));
    }
    let (after, pp) = if let Some(r) = rest.strip_prefix("bf162i") {
        (r, 3u8)
    } else if let Some(r) = rest.strip_prefix("ph2i") {
        (r, 0u8)
    } else if let Some(r) = rest.strip_prefix("ps2i") {
        (r, 1u8)
    } else {
        return None;
    };
    // The unsigned marker sits before the size suffix
    // (`...2iubs`): the remainder is `[u]bs`.
    let body = after.strip_suffix("bs")?;
    let unsigned = body == "u";
    if !unsigned && !body.is_empty() {
        return None;
    }
    let opcode = match (tt, unsigned) {
        (false, false) => 0x69,
        (false, true) => 0x6b,
        (true, false) => 0x68,
        (true, true) => 0x6a,
    };
    Some((pp, Some(false), opcode, None))
}

fn manual_evex_stmt(mn: &str, operands: &[Operand], line_no: u32) -> Option<Result<Stmt, String>> {
    let (pp, w_opt, opcode, disp_override) = manual_evex_params(mn)?;
    let bad = || format!("operand type mismatch for `{mn}'");
    if operands.len() != 2 {
        return Some(Err(bad()));
    }
    let dest_op = &operands[0];
    let rmop = &operands[1];
    if dest_op.basereg < 0 || dest_op.disp.is_some() || dest_op.imm.is_some() {
        return Some(Err(bad()));
    }
    let dest = regs::val(dest_op.basereg as usize);
    let ll: u8 = if regs::flags(dest_op.basereg as usize) & op::REG_CLASS_RM_ZMM != 0 {
        2
    } else if regs::flags(dest_op.basereg as usize) & op::REG_CLASS_RM_YMM != 0 {
        1
    } else {
        0
    };
    let rm = if rmop.basereg >= 0 && rmop.disp.is_none() && rmop.imm.is_none() {
        RawRm::Reg(rmop.basereg)
    } else if rmop.disp.is_some() {
        RawRm::Mem {
            base: (rmop.basereg >= 0).then_some(rmop.basereg),
            index: (rmop.indexreg >= 0).then_some(rmop.indexreg),
            scale: if rmop.scale == 0 { 1 } else { rmop.scale },
            disp: rmop.disp.clone().unwrap_or(Expr::Int(0)),
            rel: rmop.eaflags & eaf::REL != 0,
            force_sib: rmop.eaflags & eaf::SIB != 0,
        }
    } else {
        return Some(Err(bad()));
    };
    let (base_val, index_val, rm_reg_val, mod3) = match &rm {
        RawRm::Mem { base, index, .. } => (
            base.map_or(0, |id| regs::val(id as usize)),
            index.map_or(0, |id| regs::val(id as usize)),
            0,
            false,
        ),
        RawRm::Reg(id) => (0, 0, regs::val(*id as usize), true),
    };
    let mut p0 = 0x05u8;
    if dest & 8 == 0 {
        p0 |= 0x80;
    }
    let x_bit = if mod3 { rm_reg_val & 16 != 0 } else { index_val & 8 != 0 };
    if !x_bit {
        p0 |= 0x40;
    }
    let b_bit = if mod3 { rm_reg_val & 8 != 0 } else { base_val & 8 != 0 };
    if !b_bit {
        p0 |= 0x20;
    }
    if dest & 16 == 0 {
        p0 |= 0x10;
    }
    let w = w_opt.unwrap_or_else(|| regs::flags(dest_op.basereg as usize) & op::BITS64 != 0);
    let p1 = (if w { 0x80 } else { 0 }) | 0x7c | pp;
    let bcast = rmop.bcast;
    // Rounding/SAE decorators repurpose the LL field.
    let ll_field = if dest_op.round >= 0 {
        dest_op.round as u8
    } else if dest_op.sae {
        0
    } else {
        ll
    };
    let mut p2 = (ll_field << 5) | 0x08;
    if bcast || dest_op.round >= 0 || dest_op.sae {
        p2 |= 0x10;
    }
    if dest_op.mask >= 0 {
        p2 |= (regs::val(dest_op.mask as usize) & 7) as u8;
    }
    if dest_op.zero {
        p2 |= 0x80;
    }
    let disp_shift = match disp_override {
        Some(s) => s,
        None => match rmop.bcast_n {
            0 => 4 + ll as u32,
            n => (4 + ll as u32).saturating_sub(n.trailing_zeros()),
        },
    };
    let mut prefix = Vec::new();
    if rmop.seg >= 0 {
        prefix.push(match regs::val(rmop.seg as usize) {
            0 => 0x26,
            1 => 0x2e,
            2 => 0x36,
            3 => 0x3e,
            4 => 0x64,
            _ => 0x65,
        });
    }
    let addr32 = [rmop.basereg, rmop.indexreg].iter().any(|&r| {
        r >= 0
            && regs::flags(r as usize) & op::REG_CLASS_GPR != 0
            && regs::flags(r as usize) & op::BITS32 != 0
            && regs::flags(r as usize) & op::BITS64 == 0
    });
    if addr32 {
        prefix.push(0x67);
    }
    prefix.extend_from_slice(&[0x62, p0, p1, p2]);
    Some(Ok(Stmt::InsnRaw {
        prefix,
        opcode: vec![opcode],
        reg_field: (dest & 7) as u8,
        rm: Some(rm),
        imm: vec![],
        disp_shift,
        force_disp8: false,
        force_disp32: false,
        line: line_no,
    }))
}

/// `jmpabs $imm64`: the APX absolute jump (REX2 00 A1 imm64).
fn parse_jmpabs(g: &[GTok], idx: usize, line_no: u32, lineno: usize, numlabels: &NumLabels) -> Result<Stmt, String> {
    let mut t = GToks { g: &g[idx + 1..], pos: 0 };
    if matches!(t.peek(), Some(GTok::Imm)) {
        t.bump();
    }
    let e = t.expr(lineno, numlabels)?;
    if t.pos < t.g.len() {
        return Err("unexpected token after jmpabs operand".into());
    }
    Ok(Stmt::InsnRaw {
        prefix: vec![0xd5, 0x00],
        opcode: vec![0xa1],
        reg_field: 0,
        rm: None,
        imm: vec![(e, Some(8))],
        disp_shift: 0,
        force_disp8: false,
        force_disp32: false,
        line: line_no,
    })
}

pub fn parse_x86_insn(g: &[GTok], line_no: u32, lineno: usize, numlabels: &NumLabels, aliases: &RegAliases, noprefix: bool, arch: &str, bits: u8, equ_defs: &EquDefs) -> Result<Stmt, String> {
    // Split off instruction prefixes (lock/rep/...).
    let mut idx = 0;
    let mut prefixes = Vec::new();
    let mut seg_prefix: i32 = -1;
    // Encoding forcers: `{vex}` / `{evex}` / `{rex}` before the mnemonic.
    while matches!(g.get(idx), Some(GTok::Punct("{"))) {
        match (g.get(idx + 1), g.get(idx + 2)) {
            (Some(GTok::Ident(name)), Some(GTok::Punct("}")))
                if matches!(name.as_str(), "vex" | "vex2" | "vex3" | "evex" | "rex" | "rex2" | "load" | "store" | "disp8" | "disp32" | "nf" | "nooptimize" | "noimm8s") =>
            {
                match name.as_str() {
                    // {nf} is a promoted-EVEX encoding with the NF bit.
                    "nf" => {
                        prefixes.push("force_evex".to_string());
                        prefixes.push("force_nf".to_string());
                    }
                    other => prefixes.push(format!("force_{other}")),
                }
                idx += 3;
            }
            _ => break,
        }
    }
    loop {
        // GAS allows `/` as a separator after a prefix word
        // (`gs/neg %eax`, `rex/fxsave (%rax)`).
        if matches!(g.get(idx), Some(GTok::Punct("/"))) {
            idx += 1;
            continue;
        }
        let Some(GTok::Ident(word)) = g.get(idx) else { break };
        let word = word.to_ascii_lowercase();
        match word.as_str() {
            "lock" | "rep" | "repe" | "repz" | "repne" | "repnz" | "bnd" | "xacquire" | "xrelease" | "notrack" | "data16" | "data32" | "addr32" | "addr16" => {
                prefixes.push(word.clone());
                idx += 1;
            }
            w if is_rex_prefix(w) => {
                prefixes.push(word.clone());
                idx += 1;
            }
            w if SEG_REGS.contains(&w) => {
                seg_prefix = regs::lookup(w).expect("segment register name") as i32;
                idx += 1;
            }
            _ => break,
        }
    }
    if idx >= g.len()
        && let Some(bytes) = lone_prefix_bytes(&prefixes, seg_prefix)
    {
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(bytes)],
            line: line_no,
        });
    }
    let GTok::Ident(mn) = g.get(idx).ok_or("expected instruction after prefix")? else {
        return Err(format!("expected instruction, got {:?}", g.get(idx)));
    };
    let mn = mn.to_ascii_lowercase();
    // `sysretq` differs from `sysretl` only by REX.W, which the NASM
    // table does not model for a no-operand instruction. Emit it
    // directly so a 64-bit syscall returns to 64-bit user mode.
    if mn == "sysretq" {
        if !prefixes.is_empty() || g.len() != idx + 1 {
            return Err("`sysretq' takes no operands or prefixes".into());
        }
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(vec![0x48, 0x0f, 0x07])],
            line: line_no,
        });
    }
    if let Some(bytes) = manual_noop_bytes(&mn, &prefixes, seg_prefix) {
        if g.len() != idx + 1 {
            return Err(format!("`{mn}' takes no operands"));
        }
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(bytes)],
            line: line_no,
        });
    }
    if mn.starts_with("setzu") {
        return match manual_setzu_bytes(&mn, &g[idx + 1..], &prefixes) {
            Some(bytes) => Ok(Stmt::Data {
                size: 1,
                items: vec![DataItem::Str(bytes)],
                line: line_no,
            }),
            None => Err(format!("`{mn}' takes one byte register operand")),
        };
    }
    if let Some(bytes) = manual_setcc_promoted(&mn, &g[idx + 1..]) {
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(bytes)],
            line: line_no,
        });
    }
    if matches!(mn.as_str(), "monitor" | "mwait" | "monitorx" | "mwaitx") {
        // Spelled implicit operands (`monitor %rax,%ecx,%edx`)
        // drop away; monitor forms take the 67 prefix for a
        // 32-bit first operand (or an explicit `addr32` word).
        let base: &[u8] = match mn.as_str() {
            "monitor" => &[0x0f, 0x01, 0xc8],
            "mwait" => &[0x0f, 0x01, 0xc9],
            "monitorx" => &[0x0f, 0x01, 0xfa],
            _ => &[0x0f, 0x01, 0xfb],
        };
        let first32 = match g.get(idx + 1) {
            Some(GTok::Reg(n)) | Some(GTok::Ident(n)) => regs::lookup(n).is_some_and(|r| {
                regs::flags(r) & op::BITS32 != 0 && regs::flags(r) & op::BITS64 == 0
            }),
            _ => false,
        };
        let mut bytes = Vec::new();
        if (mn.starts_with("monitor") && first32) || prefixes.iter().any(|p| p == "addr32") {
            bytes.push(0x67);
        }
        bytes.extend_from_slice(base);
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(bytes)],
            line: line_no,
        });
    }
    if mn == "jmpabs" {
        return parse_jmpabs(g, idx, line_no, lineno, numlabels);
    }
    // `sysexitq` is sysexit with REX.W (like sysretq above).
    if mn == "sysexitq" {
        if g.len() != idx + 1 {
            return Err("`sysexitq' takes no operands".into());
        }
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(vec![0x48, 0x0f, 0x35])],
            line: line_no,
        });
    }
    // `pmulhrw` (3DNow) is absent from the NASM table; its operands
    // parse through the normal loop and encode manually below.
    let gas_insn_opt = if mn == "pmulhrw" || mn == "rmpquery" || mn == "vpermil2ps" || mn == "vpermil2pd" {
        Some(GasInsn {
            intel: match mn.as_str() {
                "pmulhrw" => "pmulhrw",
                "vpermil2ps" => "vpermil2ps",
                "vpermil2pd" => "vpermil2pd",
                _ => "rmpquery",
            },
            cmp_imm: None,
            mem_size: None,
            src_size: None,
            keep_order: false,
            dir: 0,
            disp_force: 0,
        })
    } else if mn == "imulzu" {
        prefixes.push("force_evex".to_string());
        prefixes.push("force_zu".to_string());
        translate_mnemonic("imul")
    } else if manual_evex_params(&mn).is_some() {
        Some(GasInsn {
            intel: leak(&mn),
            cmp_imm: None,
            mem_size: None,
            src_size: None,
            keep_order: false,
            dir: 0,
            disp_force: 0,
        })
    } else {
        translate_mnemonic(&mn)
    };
    let Some(gas_insn) = gas_insn_opt else {
        return Err(format!("unknown or unsupported instruction `{mn}'"));
    };
    let GasInsn {
        intel,
        cmp_imm,
        mem_size,
        src_size,
        keep_order,
        dir,
        disp_force,
    } = gas_insn;
    if dir < 0 {
        prefixes.push("force_swap".to_string());
    }
    match disp_force {
        1 => prefixes.push("force_disp8".to_string()),
        2 => prefixes.push("force_disp32".to_string()),
        _ => {}
    }

    let mut opcode = if mn == "pmulhrw" || mn == "rmpquery" || mn == "vpermil2ps" || mn == "vpermil2pd" || manual_evex_params(&mn).is_some() {
        0
    } else {
        crate::parse::opcode_index(intel).ok_or_else(|| format!("unknown instruction `{intel}'"))?
    };
    let branch = is_branch_mnemonic(intel);

    let mut t = GToks { g: &g[idx + 1..], pos: 0 };
    // Branch prediction hint: `jz,pt target` / `jz,pn target`.
    if matches!(t.g.get(t.pos), Some(GTok::Punct(",")))
        && let Some(GTok::Ident(h)) = t.g.get(t.pos + 1)
        && (h == "pt" || h == "pn")
    {
        prefixes.push(format!("hint_{h}"));
        t.bump();
        t.bump();
    }
    let mut gas_operands: Vec<Operand> = Vec::new();
    // A leading `{rn-sae}`-style decorator applies to the destination.
    let mut pending_round: i8 = -1;
    let mut pending_sae = false;
    let mut pending_dfv: u8 = 0;
    // A 32-bit base/index register (or `%eip`) implies `addr32`.
    let mut implied_addr32 = false;
    // An `%axl`-style operand forces a REX byte.
    let mut force_rex_op = false;
    if t.pos < t.g.len() {
        loop {
            if matches!(t.g.get(t.pos), Some(GTok::Punct("{"))) {
                let mut tmp = Operand::imm(Expr::Int(0));
                let _ = parse_evex_decorators(&mut t, &mut tmp)?;
                if tmp.round >= 0 || tmp.sae {
                    pending_round = tmp.round;
                    pending_sae = tmp.sae;
                }
                if tmp.dfv != 0 {
                    pending_dfv = tmp.dfv;
                }
                t.eat_punct(",");
                if t.pos >= t.g.len() {
                    break;
                }
                continue;
            }
            // Segment override (`%fs:` / `%gs:`, bare in noprefix
            // mode, or a `.equ` alias for a segment register) and the
            // indirect `*`: either order (`*%es:foo`, `%es:*foo`),
            // so scan both twice.
            let mut seg: i32 = -1;
            let mut indirect = false;
            for _ in 0..2 {
                if seg < 0
                    && let (Some(GTok::Reg(name)), Some(GTok::Punct(":"))) = (t.g.get(t.pos), t.g.get(t.pos + 1))
                    && SEG_REGS.contains(&name.as_str())
                {
                    let r = regs::lookup(name).expect("segment register name");
                    seg = r as i32;
                    t.bump();
                    t.bump();
                } else if seg < 0
                    && noprefix
                    && let (Some(GTok::Ident(name)), Some(GTok::Punct(":"))) = (t.g.get(t.pos), t.g.get(t.pos + 1))
                    && SEG_REGS.contains(&name.to_ascii_lowercase().as_str())
                {
                    let r = regs::lookup(&name.to_ascii_lowercase()).expect("segment register name");
                    seg = r as i32;
                    t.bump();
                    t.bump();
                } else if seg < 0
                    && let (Some(GTok::Ident(name)), Some(GTok::Punct(":"))) = (t.g.get(t.pos), t.g.get(t.pos + 1))
                    && let Some(&r) = aliases.get(name.as_str())
                    && SEG_REGS.contains(&regs::info(r as usize).name)
                {
                    seg = r;
                    t.bump();
                    t.bump();
                }
                if !indirect {
                    // The lexer emits `*` as GTok::Star, not Punct.
                    if matches!(t.g.get(t.pos), Some(GTok::Star)) {
                        t.bump();
                        indirect = true;
                    } else if t.eat_punct("*") {
                        indirect = true;
                    }
                }
            }
            let mut force_sib = false;
            let mut empty_base = false;
            let mut operand = if matches!(t.g.get(t.pos), Some(GTok::Imm)) {
                // $immediate: size-agnostic (the suffix sizes memory).
                if seg != -1 {
                    return Err("segment override on an immediate operand".into());
                }
                t.bump();
                Operand::imm(t.expr(lineno, numlabels)?)
            } else if matches!(t.g.get(t.pos), Some(GTok::Reg(_))) {
                if seg != -1 {
                    return Err("segment override on a register operand".into());
                }
                let Some(GTok::Reg(name)) = t.bump() else { unreachable!() };
                // `%axl` & friends are the low byte with a forced REX
                // (64-bit mode only).
                let (r, forced) = match gas_reg(name) {
                    Some((r, true)) if bits == 64 => (r, true),
                    Some((r, false)) => (r, false),
                    _ => return Err(format!("unknown register `%{name}'")),
                };
                force_rex_op |= forced;
                Operand::reg(r as i32, regs::flags(r))
            } else if let Some(GTok::Ident(name)) = t.g.get(t.pos)
                && let Some(&r) = aliases.get(name.as_str())
            {
                // A `.set` register alias stands in for the register.
                if seg != -1 {
                    return Err("segment override on a register operand".into());
                }
                t.bump();
                Operand::reg(r, regs::flags(r as usize))
            } else if noprefix
                && (!branch || indirect)
                && let Some(GTok::Ident(name)) = t.g.get(t.pos)
                && let Some((r, forced)) = noprefix_reg(name, bits, arch)
            {
                // Bare register name in noprefix mode. Branch targets
                // stay symbolic (`jmp ymm8` jumps to the label).
                if seg != -1 {
                    return Err("segment override on a register operand".into());
                }
                t.bump();
                force_rex_op |= forced;
                Operand::reg(r as i32, regs::flags(r))
            } else {
                // Memory: `expr(base,index,scale)` or a bare displacement.
                // A leading `(` opens either the base group (`(%rsi)`,
                // `(a+b)(%rip)`'s trailing base) or a grouped
                // displacement (`(a + b)(%rip)`); a group holding a
                // register is the base.
                let disp = if matches!(t.g.get(t.pos), Some(GTok::Punct("["))) {
                    t.bracket_group(lineno, numlabels)?
                } else if matches!(t.g.get(t.pos), Some(GTok::Punct("("))) && !group_holds_reg(t.g, t.pos, noprefix, arch, bits, aliases) && !matches!(t.g.get(t.pos + 1), Some(GTok::Punct(","))) {
                    t.paren_group(lineno, numlabels)?
                } else {
                    t.expr_ex(lineno, numlabels, false)?
                };
                let mut base: Option<i32> = None;
                let mut index: Option<i32> = None;
                let mut scale: u8 = 1;
                let mut rel = false;
                // A base group follows the displacement when one
                // remains (`8(%rax)`, `(a+b)(%rip)`); a lone grouped
                // displacement (`(r)`) has none.
                if matches!(t.peek(), Some(GTok::Punct("("))) {
                    if !t.eat_punct("(") {
                        return Err("expected `('".into());
                    }
                    empty_base = matches!(t.peek(), Some(GTok::Punct(",")));
                    if matches!(t.g.get(t.pos), Some(GTok::Reg(_))) {
                        let Some(GTok::Reg(bname)) = t.bump() else { unreachable!() };
                        if bname == regs::RIP {
                            rel = true;
                        } else if bname == "eip" {
                            // 32-bit RIP-relative (addr32 prefix but
                            // still RIP-relative displacement).
                            rel = true;
                            implied_addr32 = true;
                        } else {
                            let r = regs::lookup(bname).ok_or_else(|| format!("unknown register `%{bname}'"))?;
                            if is_gpr32(r) {
                                implied_addr32 = true;
                            }
                            base = Some(r as i32);
                        }
                    } else if let Some(GTok::Ident(name)) = t.g.get(t.pos)
                        && let Some(&r) = aliases.get(name.as_str())
                    {
                        // A `.set` register alias as the base (or rip).
                        t.bump();
                        if regs::info(r as usize).name == regs::RIP {
                            rel = true;
                        } else {
                            if is_gpr32(r as usize) {
                                implied_addr32 = true;
                            }
                            base = Some(r);
                        }
                    } else if noprefix
                        && let Some(GTok::Ident(name)) = t.g.get(t.pos).cloned()
                    {
                        let lower = name.to_ascii_lowercase();
                        if lower == regs::RIP {
                            t.bump();
                            rel = true;
                        } else if lower == "eip" {
                            t.bump();
                            rel = true;
                            implied_addr32 = true;
                        } else if let Some((r, forced)) = noprefix_reg(&lower, bits, arch) {
                            t.bump();
                            force_rex_op |= forced;
                            if is_gpr32(r) {
                                implied_addr32 = true;
                            }
                            base = Some(r as i32);
                        }
                    }
                    if t.eat_punct(",") {
                        // Scale-only form (`(%esp,1)`): a bare scale
                        // with no index register (literal, or a quoted
                        // `.equ` constant name as in sib.s).
                        if let Some(GTok::Int(k)) = t.g.get(t.pos)
                            && matches!(*k, 1 | 2 | 4 | 8)
                            && matches!(t.g.get(t.pos + 1), Some(GTok::Punct(")")))
                        {
                            scale = *k as u8;
                            t.bump();
                        } else if matches!(t.g.get(t.pos + 1), Some(GTok::Punct(")")))
                            && let Some(k) = match t.g.get(t.pos) {
                                Some(GTok::Str(b)) => equ_scale(equ_defs, &String::from_utf8_lossy(b)),
                                Some(GTok::Ident(n)) => equ_scale(equ_defs, n),
                                _ => None,
                            }
                        {
                            scale = k;
                            t.bump();
                        } else if matches!(t.g.get(t.pos), Some(GTok::Reg(_))) {
                            let Some(GTok::Reg(iname)) = t.bump() else { unreachable!() };
                            if iname == "riz" || iname == "eiz" {
                                // GAS spells "no index" (%riz/%eiz) with
                                // an explicit SIB byte. %eiz is the
                                // 32-bit spelling and implies addr32.
                                force_sib = true;
                                if iname == "eiz" {
                                    implied_addr32 = true;
                                }
                            } else {
                                let r = regs::lookup(iname).ok_or_else(|| format!("unknown register `%{iname}'"))?;
                                if is_gpr32(r) {
                                    implied_addr32 = true;
                                }
                                index = Some(r as i32);
                            }
                        } else if let Some(GTok::Ident(name)) = t.g.get(t.pos)
                            && let Some(&r) = aliases.get(name.as_str())
                        {
                            t.bump();
                            if is_gpr32(r as usize) {
                                implied_addr32 = true;
                            }
                            index = Some(r);
                        } else if noprefix
                            && let Some(GTok::Ident(name)) = t.g.get(t.pos).cloned()
                        {
                            let lower = name.to_ascii_lowercase();
                            if lower == "riz" || lower == "eiz" {
                                t.bump();
                                force_sib = true;
                                if lower == "eiz" {
                                    implied_addr32 = true;
                                }
                            } else if let Some((r, forced)) = noprefix_reg(&lower, bits, arch) {
                                t.bump();
                                force_rex_op |= forced;
                                if is_gpr32(r) {
                                    implied_addr32 = true;
                                }
                                index = Some(r as i32);
                            }
                        }
                        if t.eat_punct(",") {
                            if matches!(t.peek(), Some(GTok::Punct("("))) {
                                // Parenthesized constant scale (`(1 << 2)`).
                                let e = t.paren_group(lineno, numlabels)?;
                                match const_eval(&e) {
                                    Some(k) if matches!(k, 1 | 2 | 4 | 8) => scale = k as u8,
                                    _ => return Err("expected scale".into()),
                                }
                            } else {
                                match t.bump() {
                                    Some(GTok::Int(k)) => {
                                        if !matches!(k, 1 | 2 | 4 | 8) {
                                            return Err(format!("invalid scale {k}"));
                                        }
                                        scale = *k as u8;
                                    }
                                    // Quoted (or bare) `.equ` constant
                                    // scale name (`"scale(1)"` in sib.s).
                                    Some(GTok::Str(b)) => match equ_scale(equ_defs, &String::from_utf8_lossy(&b)) {
                                        Some(k) => scale = k,
                                        None => return Err("expected scale".into()),
                                    },
                                    Some(GTok::Ident(n)) => match equ_scale(equ_defs, &n) {
                                        Some(k) => scale = k,
                                        None => return Err("expected scale".into()),
                                    },
                                    _ => return Err("expected scale".into()),
                                }
                            }
                        }
                    }
                    if !t.eat_punct(")") {
                        return Err("expected `)'".into());
                    }
                }

                // Jump targets are immediates; everything else is memory.
                // A bare displacement (no parens) is an absolute address
                // (SIB disp32; moffs for movabs), not RIP-relative.
                if branch && !indirect && base.is_none() && index.is_none() && !rel {
                    // Explicit size suffixes (`calll`, `jmpw`) size
                    // the branch displacement form.
                    let suffix_bits = match mn.as_bytes().last() {
                        Some(b'l') if mn.len() > 1 && is_branch_mnemonic(&mn[..mn.len() - 1]) => op::BITS32,
                        Some(b'w') if mn.len() > 1 && is_branch_mnemonic(&mn[..mn.len() - 1]) => op::BITS16,
                        Some(b'q') if mn.len() > 1 && is_branch_mnemonic(&mn[..mn.len() - 1]) => op::BITS64,
                        _ => 0,
                    };
                    let mut imm_op = Operand::imm(disp);
                    if suffix_bits != 0 {
                        imm_op.ty |= suffix_bits;
                    }
                    gas_operands.push(imm_op);
                    if !t.eat_punct(",") {
                        break;
                    }
                    continue;
                }

                // All memory can match any r/m template (nasm mref_set_optype);
                // `*` only distinguishes branch targets from labels.
                let mut ty = op::MEMORY_ANY;
                let bits = src_size.or(mem_size);
                if let Some(b) = bits {
                    ty = ty & !op::SIZE_MASK | b;
                }
                let bare_abs = base.is_none() && index.is_none() && !rel;
                // Bare absolute displacements take the SIB form only
                // in 64-bit addressing (decided in process_ea); in
                // 32-bit addressing they are plain disp32.
                let eaflags = if rel { eaf::REL } else { 0 };
                if bare_abs {
                    ty |= op::MEM_OFFS;
                }
                let mut operand = Operand {
                    ty,
                    basereg: -1,
                    indexreg: -1,
                    scale,
                    seg,
                    disp: Some(disp),
                    imm: None,
                    eaflags,
                    mask: -1,
                    zero: false,
                    bcast: false,
                    bcast_n: 0,
                    mem_size: 0,
                    dfv: 0,
                    round: -1,
                    sae: false,
                };
                if let Some(b) = base {
                    operand.basereg = b;
                }
                if let Some(i) = index {
                    operand.indexreg = i;
                }
                // Narrow by both registers' flags as a union (a VSIB
                // vector index keeps its class alongside the GPR base).
                match (base, index) {
                    (Some(b), Some(i)) => operand.ty &= (regs::flags(b as usize) | regs::flags(i as usize)) | !op::RN_L16,
                    (Some(b), None) => operand.ty &= regs::flags(b as usize) | !op::RN_L16,
                    (None, Some(i)) => operand.ty &= regs::flags(i as usize) | !op::RN_L16,
                    (None, None) => {}
                }
                // kmov loads type their memory operand with the opmask
                // r/m class; VSIB gathers carry the X/Y/ZMEM subclass
                // of their index register. Keep both reachable.
                operand.ty |= op::RM_OPMASK | op::MEMORY;
                if let Some(i) = index {
                    let f = regs::flags(i as usize);
                    operand.ty |= if f & op::REG_CLASS_RM_ZMM != 0 {
                        op::ZMEM
                    } else if f & op::REG_CLASS_RM_YMM != 0 {
                        op::YMEM
                    } else if f & op::REG_CLASS_RM_XMM != 0 {
                        op::XMEM
                    } else {
                        0
                    };
                }
                if operand.ty & op::SIZE_MASK == 0 {
                    operand.ty |= op::RM_SEL;
                }
                operand
            };
            if force_sib {
                operand.eaflags |= eaf::SIB;
            }
            if empty_base && operand.indexreg >= 0 {
                operand.eaflags |= eaf::SIB;
            }
            let _ = parse_evex_decorators(&mut t, &mut operand)?;
            gas_operands.push(operand);
            if !t.eat_punct(",") {
                break;
            }
        }
        if t.pos < t.g.len() {
            return Err(format!("unexpected token after operands: {:?}", t.g[t.pos]));
        }
    }

    if pending_round >= 0 || pending_sae {
        if let Some(dest) = gas_operands.last_mut() {
            dest.round = pending_round;
            dest.sae = pending_sae;
        }
    }
    // `fnstsw %ax` / `fstsw %ax` (and the bare forms): DF E0.
    if prefixes.is_empty()
        && seg_prefix < 0
        && matches!(mn.as_str(), "fnstsw" | "fstsw")
        && (gas_operands.is_empty()
            || (gas_operands.len() == 1
                && gas_operands[0].basereg >= 0
                && gas_operands[0].disp.is_none()
                && regs::val(gas_operands[0].basereg as usize) == 0
                && regs::flags(gas_operands[0].basereg as usize) & op::BITS16 != 0))
    {
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(vec![0xdf, 0xe0])],
            line: line_no,
        });
    }
    // GAS x87 arithmetic register forms (see x87_arith_bytes).
    if prefixes.is_empty() && seg_prefix < 0
        && let Some(bytes) = x87_arith_bytes(&mn, &gas_operands)
    {
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(bytes)],
            line: line_no,
        });
    }
    if implied_addr32 && !prefixes.iter().any(|p| p == "addr32") {
        prefixes.push("addr32".to_string());
    }
    if force_rex_op && !prefixes.iter().any(|p| p == "force_rex") {
        prefixes.push("force_rex".to_string());
    }
    prefixes.push("gnu_pref".to_string());
    if arch.contains("avx10") {
        prefixes.push("prefer_evex".to_string());
    }

    // vcmp pseudo-ops carry their predicate as the first operand.
    if let Some(pred) = cmp_imm
        && gas_operands.len() == 3
    {
        gas_operands.insert(0, Operand::imm(Expr::Int(pred)));
    }
    // One-operand shifts (`shrl %edx`) shift by one in GAS: fill the
    // missing immediate ahead of the r/m operand.
    if SHIFT_MNEMONICS.contains(&intel) && gas_operands.len() == 1 {
        gas_operands.insert(0, Operand::imm(Expr::Int(1)));
    }
    // One-operand `in`/`out`: the accumulator operand is implicit
    // at the mode's operand size (`in $0` is in ax,$0 in .code16,
    // eax elsewhere); operand-size prefix words do not apply.
    if gas_operands.len() == 1 && matches!(intel, "in" | "out") {
        prefixes.retain(|p| p != "data16" && p != "data32");
        let r = regs::lookup(if bits == 16 { "ax" } else { "eax" }).expect("accumulator");
        if intel == "in" {
            gas_operands.push(Operand::reg(r as i32, regs::flags(r)));
        } else {
            gas_operands.insert(0, Operand::reg(r as i32, regs::flags(r)));
        }
    }
    // `clr %reg`: xor the register with itself.
    if matches!(mn.as_str(), "clr" | "clrb" | "clrw" | "clrl" | "clrq") && gas_operands.len() == 1 {
        let op = gas_operands[0].clone();
        gas_operands.push(op);
    }

    if seg_prefix >= 0 {
        if let Some(o) = gas_operands.iter_mut().find(|o| o.disp.is_some()) {
            o.seg = seg_prefix;
        } else {
            // No memory operand to carry it (`gs/neg %eax`): the
            // segment prefix word rides on the instruction instead.
            prefixes.push(regs::info(seg_prefix as usize).name.to_string());
        }
    }
    let mut operands = gas_operands;
    if !keep_order {
        operands.reverse();
    }
    // APX CCMP/CTEST templates carry a leading FOURBITS immediate
    // slot holding the DFV mask (`{dfv=...}` or empty).
    if intel.starts_with("ccmp") || intel.starts_with("ctest") {
        let mut dummy = Operand::imm(Expr::Int(pending_dfv as i64));
        dummy.ty = op::FOURBITS;
        operands.insert(0, dummy);
        // CTEST has only the store-direction templates; a {load}
        // form swaps the two real operands instead, as does a
        // memory-first written form (register second).
        if intel.starts_with("ctest") && operands.len() == 3 {
            let load_swap = prefixes.iter().any(|p| p == "force_load");
            let mem_second = operands[1].disp.is_none() && operands[2].disp.is_some();
            if load_swap || mem_second {
                operands.swap(1, 2);
            }
        }
    }

    // String instructions with explicitly spelled implicit operands
    // (`cmpsb (%edi), %es:(%esi)`): GAS accepts memory operands for
    // the implicit source/destination and encodes the plain string
    // form. Segment overrides on the spelled operands still ride.
    if let Some(bytes) = bare_string_bytes(&mn, &operands, bits, &prefixes, seg_prefix, intel) {
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(bytes)],
            line: line_no,
        });
    }
    if STRING_OPS.contains(&intel)
        && !operands.is_empty()
        && operands.iter().all(|o| o.disp.is_some() || is_dx_reg(o))
    {
        string_drop_prefixes(intel, &operands, bits, &mut prefixes);
        operands.clear();
    }

    // `movq` with a vector operand is the SSE move, not the integer
    // alias (`movq 0x00(%rdx),%xmm6`).
    if mn == "movq" && operands.iter().any(|o| o.ty & op::REGISTER != 0 && o.ty & op::REG_CLASS_VECTOR != 0)
        && let Some(sse) = crate::parse::opcode_index("movq")
    {
        opcode = sse;
    }

    downgrade_gpr64(&mut operands, intel);
    if intel == "vmovw" {
        for o in operands.iter_mut() {
            if o.basereg >= 0 && o.indexreg < 0 && o.disp.is_none() && o.imm.is_none()
                && o.ty & op::REG_CLASS_GPR != 0 && o.ty & op::BITS32 != 0 && o.ty & op::BITS64 == 0
            {
                o.ty = o.ty & !op::BITS32 | op::BITS16;
            }
        }
    }

    // GAS `movd` with a 64-bit GPR operand is the SSE `movq` form
    // (`movd %rax,%xmm1` encodes with REX.W); the mirror `vmovd`.
    let mov_alias = match intel {
        "movd" => Some("movq"),
        "vmovd" => Some("vmovq"),
        _ => None,
    };
    if let Some(alias) = mov_alias
        && operands.iter().any(|o| o.basereg >= 0 && o.indexreg < 0 && o.disp.is_none() && o.ty & op::REG_CLASS_GPR != 0 && o.ty & op::BITS64 != 0)
        && let Some(i) = crate::parse::opcode_index(alias)
    {
        opcode = i;
    }

    // The `q` in pcmpestriq & friends is REX.W, not a memory size.
    if matches!(mn.as_str(), "pcmpestriq" | "pcmpestrmq" | "pcmpistriq" | "pcmpistrmq") {
        prefixes.push("rex.w".to_string());
    }
    // crc32's 64-bit-destination byte-source template lacks the o64
    // bytecode; force REX.W for a 64-bit GPR destination.
    if intel == "crc32"
        && operands.first().is_some_and(|o| o.basereg >= 0 && o.disp.is_none() && o.ty & op::REG_CLASS_GPR != 0 && o.ty & op::BITS64 != 0)
    {
        prefixes.push("rex.w".to_string());
    }
    // Plain `ptwrite` in .code16 takes no operand-size prefix from
    // its template (an explicit data16/data32 word still rides).
    if intel.starts_with("ptwrite")
        && bits == 16
        && !prefixes.iter().any(|p| p == "data16" || p == "data32")
    {
        prefixes.push("no_osize".to_string());
    }
    // Unsuffixed crc32 with a memory source drops the operand-size
    // prefix in .code16 (GNU quirk shared with bare string ops).
    if mn == "crc32"
        && bits == 16
        && operands.last().is_some_and(|o| o.disp.is_some())
    {
        prefixes.push("no_osize".to_string());
    }

    // GAS `movsb`/`movsw`/`movsl` with operands are the sign-extending
    // moves (`movsb %al,%ax` is movsbw), not the string instruction:
    // remap to movsx and size a memory source by the suffix.
    if matches!(mn.as_str(), "movsb" | "movsw" | "movsl") && operands.len() == 2 {
        let src_bits = match mn.as_str() {
            "movsb" => op::BITS8,
            "movsw" => op::BITS16,
            _ => op::BITS32,
        };
        if let Some(i) = crate::parse::opcode_index("movsx") {
            opcode = i;
            // Source is the last operand in Intel order.
            if let Some(src) = operands.last_mut()
                && src.disp.is_some()
            {
                src.ty = src.ty & !op::SIZE_MASK | src_bits;
            }
        }
    }

    // `rmpquery` is F3 0F 01 FD; the EAX/ECX/EDX operands are
    // implicit and may be spelled (a 32-bit first operand adds the
    // addr32 prefix, as in GNU as).
    if mn == "rmpquery" {
        let bytes: Vec<u8> = match operands.len() {
            0 => vec![0xf3, 0x0f, 0x01, 0xfd],
            3 if operands.iter().all(|o| o.basereg >= 0 && o.disp.is_none() && o.imm.is_none()) => {
                // Intel order after reversal: the written first
                // operand (%eax form) is last.
                let first_written = &operands[2];
                if first_written.ty & op::BITS32 != 0 && first_written.ty & op::BITS64 == 0 {
                    vec![0x67, 0xf3, 0x0f, 0x01, 0xfd]
                } else {
                    vec![0xf3, 0x0f, 0x01, 0xfd]
                }
            }
            _ => return Err("operand type mismatch for `rmpquery'".into()),
        };
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(bytes)],
            line: line_no,
        });
    }

    if let Some(r) = manual_evex_stmt(&mn, &operands, line_no) {
        return r;
    }

    // VPERMIL2PS/PD (XOP): VEX.66.0F3A 48/49 with imm8 selector;
    // operands post-reversal are [dest, src1(vvvv), srcB(rm),
    // srcA(packed into imm8[7:4]), imm].
    if mn == "vpermil2ps" || mn == "vpermil2pd" {
        return vpermil2_stmt(&mn, &operands, line_no);
    }

    // 3DNow `pmulhrw`: 0F 0F /r imm8(B7), MMX register destination.
    if mn == "pmulhrw" {
        let bad = || "operand type mismatch for `pmulhrw'".to_string();
        if operands.len() != 2 {
            return Err(bad());
        }
        let dest = &operands[0];
        let src = &operands[1];
        let is_mmx_reg = |o: &Operand| {
            o.basereg >= 0 && o.disp.is_none() && o.imm.is_none() && o.ty & op::REG_CLASS_RM_MMX != 0
        };
        if !is_mmx_reg(dest) {
            return Err(bad());
        }
        let rm = if is_mmx_reg(src) {
            RawRm::Reg(src.basereg)
        } else if src.disp.is_some() {
            RawRm::Mem {
                base: (src.basereg >= 0).then_some(src.basereg),
                index: (src.indexreg >= 0).then_some(src.indexreg),
                scale: if src.scale == 0 { 1 } else { src.scale },
                disp: src.disp.clone().unwrap_or(Expr::Int(0)),
                rel: src.eaflags & eaf::REL != 0,
                force_sib: src.eaflags & eaf::SIB != 0,
            }
        } else {
            return Err(bad());
        };
        let mut prefix = Vec::new();
        if src.seg >= 0 {
            prefix.push(match regs::val(src.seg as usize) {
                0 => 0x26,
                1 => 0x2e,
                2 => 0x36,
                3 => 0x3e,
                4 => 0x64,
                _ => 0x65,
            });
        }
        return Ok(Stmt::InsnRaw {
            prefix,
            opcode: vec![0x0f, 0x0f],
            reg_field: (regs::val(dest.basereg as usize) & 7) as u8,
            rm: Some(rm),
            imm: vec![(Expr::Int(0xb7), Some(1))],
            disp_shift: 0,
            force_disp8: false,
            force_disp32: false,
            line: line_no,
        });
    }

    Ok(Stmt::Insn(crate::arch::Insn::X86(X86Insn {
        opcode,
        prefixes,
        operands,
        bits: 64,
        gcc16: false,
        line: line_no,
    })))
}

const INTEL_SIZES: &[(&str, u64)] = &[
    ("byte", op::BITS8),
    ("word", op::BITS16),
    ("dword", op::BITS32),
    ("fword", op::BITS32),
    ("qword", op::BITS64),
    ("tbyte", op::BITS80),
    ("tword", op::BITS80),
    ("xmmword", op::BITS128),
    ("oword", op::BITS128),
    ("ymmword", op::BITS256),
    ("yword", op::BITS256),
    ("zmmword", op::BITS512),
    ("zword", op::BITS512),
];

fn intel_opcode(mn: &str) -> Option<(usize, Option<u64>)> {
    // Bare string mnemonics take the dword form (as in AT&T mode).
    {
        let mapped = match mn {
            "movs" => Some("movsd"),
            "cmps" => Some("cmpsd"),
            "lods" => Some("lodsd"),
            "stos" => Some("stosd"),
            "scas" => Some("scasd"),
            "ins" => Some("insd"),
            "outs" => Some("outsd"),
            _ => None,
        };
        if let Some(m) = mapped
            && let Some(i) = crate::parse::opcode_index(m)
        {
            return Some((i, None));
        }
    }
    // Sized integer forms (`addd`, `movw`, ...): the suffix is the
    // operand size and must reach the memory operand. `movd`/`movq`
    // keep their table entries (SSE forms).
    {
        let sized: Option<(&str, u64)> = match mn.as_bytes().last() {
            Some(b'b') => Some((&mn[..mn.len() - 1], op::BITS8)),
            Some(b'w') => Some((&mn[..mn.len() - 1], op::BITS16)),
            Some(b'l') => Some((&mn[..mn.len() - 1], op::BITS32)),
            Some(b'q') => Some((&mn[..mn.len() - 1], op::BITS64)),
            Some(b'd') => Some((&mn[..mn.len() - 1], op::BITS32)),
            _ => None,
        };
        if let Some((base, size)) = sized
            && matches!(base, "add" | "adc" | "and" | "cmp" | "or" | "sbb" | "sub" | "xor" | "test" | "inc" | "dec" | "neg" | "not" | "nop")
            && let Some(i) = crate::parse::opcode_index(base)
        {
            return Some((i, Some(size)));
        }
        if let Some((base, size)) = sized
            && base == "mov"
            && !matches!(mn, "movd" | "movq")
            && let Some(i) = crate::parse::opcode_index(base)
        {
            return Some((i, Some(size)));
        }
    }
    if matches!(mn, "clr" | "clrb" | "clrw" | "clrl" | "clrq") {
        let size = match mn {
            "clrb" => Some(op::BITS8),
            "clrw" => Some(op::BITS16),
            "clrl" => Some(op::BITS32),
            "clrq" => Some(op::BITS64),
            _ => None,
        };
        return crate::parse::opcode_index("xor").map(|i| (i, size));
    }
    if let Some((base, _)) = cmp_pseudo(mn)
        && let Some(i) = crate::parse::opcode_index(&base)
    {
        return Some((i, None));
    }
    if let Some((base, _)) = vpcom_pseudo(mn)
        && let Some(i) = crate::parse::opcode_index(&base)
    {
        return Some((i, None));
    }
    if let Some((base, size)) = strip_size_suffix(mn)
        && SHIFT_MNEMONICS.contains(&base)
        && let Some(i) = crate::parse::opcode_index(base)
    {
        return Some((i, Some(size)));
    }
    if let Some(i) = crate::parse::opcode_index(mn) {
        let size = match mn {
            "movd" => Some(op::BITS32),
            "movq" => Some(op::BITS64),
            "movsx" | "movzx" => Some(op::BITS8),
            _ => None,
        };
        return Some((i, size));
    }
    if mn.starts_with("vbitrev") && matches!(mn.as_bytes().last(), Some(b'b' | b'w' | b'd' | b'q'))
        && let Some(i) = crate::parse::opcode_index("vbitrev")
    {
        return Some((i, None));
    }
    // `q` sizes the GPR destination (cvtss2siq) or is REX.W
    // (pcmpestriq), never the memory operand.
    if let Some(base) = mn.strip_suffix('q')
        && (base.ends_with("2si") || matches!(base, "pcmpestri" | "pcmpestrm" | "pcmpistri" | "pcmpistrm"))
        && let Some(i) = crate::parse::opcode_index(base)
    {
        return Some((i, None));
    }
    if let Some((base, size)) = strip_size_suffix(mn)
        && let Some(i) = crate::parse::opcode_index(base)
    {
        return Some((i, Some(size)));
    }
    // NASM-style `d` suffix for 32-bit forms in Intel syntax
    // (`nopd`, `addd`); AT&T syntax rejects these.
    if let Some(base) = mn.strip_suffix('d')
        && let Some(i) = crate::parse::opcode_index(base)
    {
        return Some((i, Some(op::BITS32)));
    }
    if let Some((base, size)) = x87_size_suffix(mn)
        && let Some(i) = crate::parse::opcode_index(base)
    {
        return Some((i, Some(size)));
    }
    match mn.as_bytes().last() {
        Some(b'z') => crate::parse::opcode_index(&mn[..mn.len() - 1]).map(|i| (i, Some(op::BITS512))),
        Some(b'y') => crate::parse::opcode_index(&mn[..mn.len() - 1]).map(|i| (i, Some(op::BITS256))),
        Some(b'x') => crate::parse::opcode_index(&mn[..mn.len() - 1]).map(|i| (i, Some(op::BITS128))),
        _ => None,
    }
}

fn expr_has_sym(e: &Expr) -> bool {
    match e {
        Expr::Sym(_) | Expr::QuotedSym(_) => true,
        Expr::Mod { inner, .. } => expr_has_sym(inner),
        Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Div(a, b) | Expr::Shl(a, b) | Expr::Shr(a, b) | Expr::And(a, b) | Expr::Or(a, b) | Expr::Xor(a, b) => expr_has_sym(a) || expr_has_sym(b),
        Expr::Neg(a) | Expr::BitNot(a) => expr_has_sym(a),
        Expr::Cmp { l, r, .. } => expr_has_sym(l) || expr_has_sym(r),
        Expr::LogAnd(a, b) | Expr::LogOr(a, b) => expr_has_sym(a) || expr_has_sym(b),
        _ => false,
    }
}

/// Whether a bare Intel-mode expression denotes an address
/// (a symbol possibly adjusted by constants) rather than a value:
/// label differences (`0b - .Lorg`) are immediates in GNU as.
fn is_address_expr(e: &Expr) -> bool {
    match e {
        Expr::Sym(_) | Expr::QuotedSym(_) => true,
        Expr::Mod { inner, .. } => is_address_expr(inner),
        Expr::Add(a, b) | Expr::Sub(a, b) => {
            (is_address_expr(a) && !expr_has_sym(b)) || (is_address_expr(b) && !expr_has_sym(a))
        }
        Expr::Neg(a) => is_address_expr(a),
        _ => false,
    }
}

/// Intel-syntax (`.intel_syntax`) instruction parsing over GAS tokens:
/// dest-first operands, `[]` memory, bare registers/immediates.
pub fn parse_intel_insn(g: &[GTok], line_no: u32, lineno: usize, numlabels: &NumLabels, aliases: &RegAliases, equ_defs: &EquDefs, bits: u8, gcc16: bool, arch_name: &str) -> Result<Stmt, String> {
    let mut idx = 0;
    let mut prefixes = Vec::new();
    let mut seg_prefix: i32 = -1;
    while matches!(g.get(idx), Some(GTok::Punct("{"))) {
        match (g.get(idx + 1), g.get(idx + 2)) {
            (Some(GTok::Ident(name)), Some(GTok::Punct("}")))
                if matches!(name.as_str(), "vex" | "vex2" | "vex3" | "evex" | "rex" | "rex2" | "load" | "store" | "disp8" | "disp32" | "nf" | "nooptimize" | "noimm8s") =>
            {
                match name.as_str() {
                    // {nf} is a promoted-EVEX encoding with the NF bit.
                    "nf" => {
                        prefixes.push("force_evex".to_string());
                        prefixes.push("force_nf".to_string());
                    }
                    other => prefixes.push(format!("force_{other}")),
                }
                idx += 3;
            }
            _ => break,
        }
    }
    loop {
        // GAS allows `/` as a separator after a prefix word
        // (`gs/neg %eax`, `rex/fxsave (%rax)`).
        if matches!(g.get(idx), Some(GTok::Punct("/"))) {
            idx += 1;
            continue;
        }
        let Some(GTok::Ident(word)) = g.get(idx) else { break };
        let word = word.to_ascii_lowercase();
        match word.as_str() {
            "lock" | "rep" | "repe" | "repz" | "repne" | "repnz" | "bnd" | "xacquire" | "xrelease" | "notrack" | "data16" | "data32" | "addr32" | "addr16" => {
                prefixes.push(word.clone());
                idx += 1;
            }
            w if is_rex_prefix(w) => {
                prefixes.push(word.clone());
                idx += 1;
            }
            w if SEG_REGS.contains(&w) => {
                seg_prefix = regs::lookup(w).expect("segment register name") as i32;
                idx += 1;
            }
            _ => break,
        }
    }
    if idx >= g.len()
        && let Some(bytes) = lone_prefix_bytes(&prefixes, seg_prefix)
    {
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(bytes)],
            line: line_no,
        });
    }
    let GTok::Ident(mn) = g.get(idx).ok_or("expected instruction after prefix")? else {
        return Err(format!("expected instruction, got {:?}", g.get(idx)));
    };
    let mn = mn.to_ascii_lowercase();
    if mn == "sysretq" {
        if !prefixes.is_empty() || g.len() != idx + 1 {
            return Err("`sysretq' takes no operands or prefixes".into());
        }
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(vec![0x48, 0x0f, 0x07])],
            line: line_no,
        });
    }
    if let Some(bytes) = manual_noop_bytes(&mn, &prefixes, seg_prefix) {
        if g.len() != idx + 1 {
            return Err(format!("`{mn}' takes no operands"));
        }
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(bytes)],
            line: line_no,
        });
    }
    if mn.starts_with("setzu") {
        return match manual_setzu_bytes(&mn, &g[idx + 1..], &prefixes) {
            Some(bytes) => Ok(Stmt::Data {
                size: 1,
                items: vec![DataItem::Str(bytes)],
                line: line_no,
            }),
            None => Err(format!("`{mn}' takes one byte register operand")),
        };
    }
    if let Some(bytes) = manual_setcc_promoted(&mn, &g[idx + 1..]) {
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(bytes)],
            line: line_no,
        });
    }
    if matches!(mn.as_str(), "monitor" | "mwait" | "monitorx" | "mwaitx") {
        // Spelled implicit operands (`monitor %rax,%ecx,%edx`)
        // drop away; monitor forms take the 67 prefix for a
        // 32-bit first operand (or an explicit `addr32` word).
        let base: &[u8] = match mn.as_str() {
            "monitor" => &[0x0f, 0x01, 0xc8],
            "mwait" => &[0x0f, 0x01, 0xc9],
            "monitorx" => &[0x0f, 0x01, 0xfa],
            _ => &[0x0f, 0x01, 0xfb],
        };
        let first32 = match g.get(idx + 1) {
            Some(GTok::Reg(n)) | Some(GTok::Ident(n)) => regs::lookup(n).is_some_and(|r| {
                regs::flags(r) & op::BITS32 != 0 && regs::flags(r) & op::BITS64 == 0
            }),
            _ => false,
        };
        let mut bytes = Vec::new();
        if (mn.starts_with("monitor") && first32) || prefixes.iter().any(|p| p == "addr32") {
            bytes.push(0x67);
        }
        bytes.extend_from_slice(base);
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(bytes)],
            line: line_no,
        });
    }
    if mn == "jmpabs" {
        return parse_jmpabs(g, idx, line_no, lineno, numlabels);
    }
    // `sysexitq` is sysexit with REX.W (like sysretq above).
    if mn == "sysexitq" {
        if g.len() != idx + 1 {
            return Err("`sysexitq' takes no operands".into());
        }
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(vec![0x48, 0x0f, 0x35])],
            line: line_no,
        });
    }
    let (mn_name, force_store) = match mn.strip_suffix(".s") {
        Some(b) if intel_opcode(b).is_some() => (b.to_string(), true),
        _ => (mn.clone(), false),
    };
    if force_store {
        prefixes.push("force_swap".to_string());
    }
    // `.d8` / `.d32` displacement form forcers.
    let mn_name = if let Some(b) = mn_name.strip_suffix(".d8") {
        if intel_opcode(b).is_some() {
            prefixes.push("force_disp8".to_string());
        }
        b.to_string()
    } else if let Some(b) = mn_name.strip_suffix(".d32") {
        if intel_opcode(b).is_some() {
            prefixes.push("force_disp32".to_string());
        }
        b.to_string()
    } else {
        mn_name
    };
    // Intel far-direct forms (`lcall seg,off`, `ljmp seg:off`,
    // `call seg,off`): two immediate/symbol operands separated by
    // `,` or `:`, encoded as EA/9A + off + seg raw bytes.
    if prefixes.is_empty()
        && seg_prefix < 0
        && matches!(mn_name.as_str(), "call" | "jmp" | "ljmp" | "ljmpw" | "ljmpl" | "ljmpq" | "lcall" | "lcallw" | "lcalll" | "lcallq")
    {
        let mut t = GToks { g: &g[idx + 1..], pos: 0 };
        let first_ok = match t.peek() {
            Some(GTok::Int(_)) | Some(GTok::Imm) => true,
            Some(GTok::Ident(n)) => regs::lookup(&n.to_ascii_lowercase()).is_none() && !SEG_REGS.contains(&n.to_ascii_lowercase().as_str()),
            _ => false,
        };
        if first_ok {
            if matches!(t.peek(), Some(GTok::Imm)) {
                t.bump();
            }
            if let Ok(seg) = t.expr(lineno, numlabels)
                && (t.eat_punct(",") || t.eat_punct(":"))
            {
                if matches!(t.peek(), Some(GTok::Imm)) {
                    t.bump();
                }
                if let Ok(off) = t.expr(lineno, numlabels)
                    && t.pos >= t.g.len()
                {
                    let opcode_byte = if mn_name.starts_with("ljmp") || mn_name == "jmp" { 0xea } else { 0x9a };
                    return Ok(Stmt::InsnRaw {
                        prefix: Vec::new(),
                        opcode: vec![opcode_byte],
                        reg_field: 0,
                        rm: None,
                        imm: vec![(off, Some(far_off_size(&mn_name, bits, gcc16))), (seg, Some(2))],
                        disp_shift: 0,
                        force_disp8: false,
                        force_disp32: false,
                        line: line_no,
                    });
                }
            }
        }
    }
    let (mut opcode, suffix_size) = if mn_name == "rmpquery" || mn_name == "vpermil2ps" || mn_name == "vpermil2pd" || manual_evex_params(&mn_name).is_some() {
        (0, None)
    } else if mn_name == "imulzu" {
        prefixes.push("force_evex".to_string());
        prefixes.push("force_zu".to_string());
        intel_opcode("imul").ok_or_else(|| format!("unknown or unsupported instruction `{mn}'"))?
    } else {
        intel_opcode(&mn_name).ok_or_else(|| format!("unknown or unsupported instruction `{mn}'"))?
    };
    let branch = is_branch_mnemonic(crate::insns_gen::MNEMONICS[opcode]);
    let mut t = GToks { g: &g[idx + 1..], pos: 0 };
    if matches!(t.g.get(t.pos), Some(GTok::Punct(",")))
        && let Some(GTok::Ident(h)) = t.g.get(t.pos + 1)
        && (h == "pt" || h == "pn")
    {
        prefixes.push(format!("hint_{h}"));
        t.bump();
        t.bump();
    }
    let mut operands: Vec<Operand> = Vec::new();
    let mut implied_addr32 = false;
    let mut pending_round: i8 = -1;
    let mut pending_sae = false;
    let mut pending_dfv: u8 = 0;
    if t.pos < t.g.len() {
        loop {
            if matches!(t.g.get(t.pos), Some(GTok::Punct("{"))) {
                let mut tmp = Operand::imm(Expr::Int(0));
                let _ = parse_evex_decorators(&mut t, &mut tmp)?;
                if tmp.round >= 0 || tmp.sae {
                    pending_round = tmp.round;
                    pending_sae = tmp.sae;
                }
                if tmp.dfv != 0 {
                    pending_dfv = tmp.dfv;
                }
                t.eat_punct(",");
                if t.pos >= t.g.len() {
                    break;
                }
                continue;
            }
            let mut operand = parse_intel_operand(&mut t, lineno, numlabels, aliases, equ_defs, branch, suffix_size, &mut implied_addr32)?;
            let _ = parse_evex_decorators(&mut t, &mut operand)?;
            operands.push(operand);
            if !t.eat_punct(",") {
                break;
            }
        }
        if t.pos < t.g.len() {
            return Err(format!("unexpected token after operands: {:?}", t.g[t.pos]));
        }
    }
    if seg_prefix >= 0 {
        if let Some(o) = operands.iter_mut().find(|o| o.disp.is_some()) {
            o.seg = seg_prefix;
        }
    }
    // A rounding decorator written after the last Intel operand
    // applies to the destination (the first operand).
    if operands.len() > 1 && operands[0].round < 0 && !operands[0].sae {
        for op in operands.iter_mut().skip(1) {
            if op.round >= 0 || op.sae {
                pending_round = op.round;
                pending_sae = op.sae;
                op.round = -1;
                op.sae = false;
            }
        }
    }
    if pending_round >= 0 || pending_sae {
        if let Some(dest) = operands.first_mut() {
            dest.round = pending_round;
            dest.sae = pending_sae;
        }
    }
    // APX CCMP/CTEST templates carry a leading FOURBITS immediate
    // slot holding the DFV mask (`{dfv=...}` or empty).
    {
        let base_mn = crate::insns_gen::MNEMONICS[opcode];
        if base_mn.starts_with("ccmp") || base_mn.starts_with("ctest") {
            let mut dummy = Operand::imm(Expr::Int(pending_dfv as i64));
            dummy.ty = op::FOURBITS;
            operands.insert(0, dummy);
        }
    }
    if mn_name == "vpermil2ps" || mn_name == "vpermil2pd" {
        return vpermil2_stmt(&mn_name, &operands, line_no);
    }
    if let Some(r) = manual_evex_stmt(&mn_name, &operands, line_no) {
        return r;
    }
    if implied_addr32 && !prefixes.iter().any(|p| p == "addr32") {
        prefixes.push("addr32".to_string());
    }
    prefixes.push("gnu_pref".to_string());
    if arch_name.contains("avx10") {
        prefixes.push("prefer_evex".to_string());
    }
    // REX.W-ignored GPR operands and the movd/movq alias (a qword
    // memory operand or a 64-bit GPR makes `movd` the SSE `movq`).
    let intel_name = crate::insns_gen::MNEMONICS[opcode];
    // String instructions with spelled implicit operands (see the
    // AT&T parser): drop memory (and %dx) operands, keep segments.
    if operands.iter().all(|o| o.ty & op::SIZE_MASK == 0)
        && let Some(bytes) = bare_string_bytes(&mn_name, &operands, bits, &prefixes, seg_prefix, intel_name)
    {
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(bytes)],
            line: line_no,
        });
    }
    if matches!(mn_name.as_str(), "fnstsw" | "fstsw")
        && (operands.is_empty()
            || (operands.len() == 1
                && operands[0].basereg >= 0
                && operands[0].disp.is_none()
                && regs::val(operands[0].basereg as usize) == 0
                && regs::flags(operands[0].basereg as usize) & op::BITS16 != 0))
    {
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(vec![0xdf, 0xe0])],
            line: line_no,
        });
    }
    if STRING_OPS.contains(&intel_name)
        && !operands.is_empty()
        && operands.iter().all(|o| o.disp.is_some() || is_dx_reg(o))
    {
        // A size word (`byte ptr`) selects the sized string form.
        let sz = operands
            .iter()
            .find(|o| o.disp.is_some())
            .map(|o| o.ty & op::SIZE_MASK)
            .unwrap_or(0);
        let form = match sz {
            op::BITS8 => "b",
            op::BITS16 => "w",
            op::BITS64 => "q",
            _ => "",
        };
        if !form.is_empty() {
            let base = intel_name.trim_end_matches(['d', 'b', 'w', 'q']);
            if let Some(i) = crate::parse::opcode_index(&format!("{base}{form}")) {
                opcode = i;
            }
        }
        string_drop_prefixes(intel_name, &operands, bits, &mut prefixes);
        operands.clear();
    }
    // Intel `rmpquery`: F3 0F 01 FD, operands implicit (a 32-bit
    // first operand adds the addr32 prefix).
    if mn_name == "rmpquery" {
        let bytes: Vec<u8> = match operands.len() {
            0 => vec![0xf3, 0x0f, 0x01, 0xfd],
            3 if operands.iter().all(|o| o.basereg >= 0 && o.disp.is_none() && o.imm.is_none()) => {
                let first = &operands[0];
                if first.ty & op::BITS32 != 0 && first.ty & op::BITS64 == 0 {
                    vec![0x67, 0xf3, 0x0f, 0x01, 0xfd]
                } else {
                    vec![0xf3, 0x0f, 0x01, 0xfd]
                }
            }
            _ => return Err("operand type mismatch for `rmpquery'".into()),
        };
        return Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Str(bytes)],
            line: line_no,
        });
    }
    downgrade_gpr64(&mut operands, intel_name);
    // One-operand shifts shift by one in Intel syntax too.
    if SHIFT_MNEMONICS.contains(&intel_name) && operands.len() == 1 {
        operands.push(Operand::imm(Expr::Int(1)));
    }
    if let Some((_, pred)) = cmp_pseudo(&mn_name).or_else(|| vpcom_pseudo(&mn_name))
        && operands.len() == 3
    {
        operands.push(Operand::imm(Expr::Int(pred)));
    }
    if matches!(mn_name.as_str(), "clr" | "clrb" | "clrw" | "clrl" | "clrq") && operands.len() == 1 {
        let op = operands[0].clone();
        operands.push(op);
    }
    if intel_name == "vmovw" {
        for o in operands.iter_mut() {
            if o.basereg >= 0 && o.indexreg < 0 && o.disp.is_none() && o.imm.is_none()
                && o.ty & op::REG_CLASS_GPR != 0 && o.ty & op::BITS32 != 0 && o.ty & op::BITS64 == 0
            {
                o.ty = o.ty & !op::BITS32 | op::BITS16;
            }
        }
    }
    let mov_alias = match intel_name {
        "movd" => Some("movq"),
        "vmovd" => Some("vmovq"),
        _ => None,
    };
    if let Some(alias) = mov_alias
        && operands.iter().any(|o| o.basereg >= 0 && o.indexreg < 0 && o.disp.is_none() && o.imm.is_none() && o.ty & op::REG_CLASS_GPR != 0 && o.ty & op::BITS64 != 0)
        && let Some(i) = crate::parse::opcode_index(alias)
    {
        opcode = i;
    }
    if matches!(mn_name.as_str(), "pcmpestriq" | "pcmpestrmq" | "pcmpistriq" | "pcmpistrmq") {
        prefixes.push("rex.w".to_string());
    }
    if intel_name == "crc32"
        && operands.first().is_some_and(|o| o.basereg >= 0 && o.disp.is_none() && o.ty & op::REG_CLASS_GPR != 0 && o.ty & op::BITS64 != 0)
    {
        prefixes.push("rex.w".to_string());
    }
    Ok(Stmt::Insn(crate::arch::Insn::X86(X86Insn {
        opcode,
        prefixes,
        operands,
        bits: 64,
        gcc16: false,
        line: line_no,
    })))
}

fn intel_mem_operand(seg: i32, base: Option<i32>, index: Option<(i32, u8)>, disp: Expr, mem_size: Option<u64>, far: bool, rel: bool, force_sib: bool, eiz_scale: u8) -> Operand {
    let mut ty = op::MEMORY_ANY;
    if let Some(bits) = mem_size {
        ty |= bits;
    }
    if far {
        ty |= op::FAR;
    }
    let (basereg, eaflags) = if rel {
        (-1, eaf::REL)
    } else if force_sib {
        // Explicit %eiz/%riz: SIB disp32 form, never moffs.
        (base.unwrap_or(-1), eaf::SIB)
    } else if base.is_none() && index.is_some() {
        // Index-only form (`[xmm4*1+8]` VSIB): keep the SIB.
        (base.unwrap_or(-1), eaf::SIB)
    } else {
        (base.unwrap_or(-1), 0)
    };
    let mut operand = Operand {
        ty,
        basereg,
        indexreg: index.map(|(r, _)| r).unwrap_or(-1),
        scale: index.map(|(_, k)| k).unwrap_or(eiz_scale),
        seg,
        disp: Some(disp),
        imm: None,
        eaflags,
        mask: -1,
        zero: false,
        bcast: false,
        bcast_n: 0,
        mem_size: 0,
        dfv: 0,
        round: -1,
        sae: false,
    };
    if let Some(bits) = mem_size {
        operand.mem_size = match bits & op::SIZE_MASK {
            x if x == op::BITS8 => 1,
            x if x == op::BITS16 => 2,
            x if x == op::BITS32 => 4,
            x if x == op::BITS64 => 8,
            x if x == op::BITS128 => 16,
            x if x == op::BITS256 => 32,
            x if x == op::BITS512 => 64,
            _ => 0,
        };
    }
    match (basereg, index) {
        (b, Some((ir, _))) if b >= 0 => operand.ty &= (regs::flags(b as usize) | regs::flags(ir as usize)) | !op::RN_L16,
        (b, _) if b >= 0 => operand.ty &= regs::flags(b as usize) | !op::RN_L16,
        (_, Some((ir, _))) => operand.ty &= regs::flags(ir as usize) | !op::RN_L16,
        _ => {}
    }
    if basereg == -1 && index.is_none() && eaflags & eaf::REL != 0 {
        operand.ty |= op::IP_REL;
    } else if basereg == -1 && index.is_none() && !rel {
        operand.ty |= op::MEM_OFFS;
    }
    operand.ty |= op::RM_OPMASK | op::MEMORY;
    if let Some((ir, _)) = index {
        let f = regs::flags(ir as usize);
        operand.ty |= if f & op::REG_CLASS_RM_ZMM != 0 {
            op::ZMEM
        } else if f & op::REG_CLASS_RM_YMM != 0 {
            op::YMEM
        } else if f & op::REG_CLASS_RM_XMM != 0 {
            op::XMEM
        } else {
            0
        };
    }
    if operand.ty & op::SIZE_MASK == 0 {
        operand.ty |= op::RM_SEL;
    }
    // An explicit size (size word or mnemonic suffix) is the sole
    // size marking: GAS template matching keys on it exactly.
    if let Some(bits) = mem_size {
        operand.ty = operand.ty & !op::SIZE_MASK | bits;
    }
    operand
}

enum TermReg {
    Rip,
    Eip,
    Eiz(bool),
    Reg(i32),
}

/// If a bracket term chunk is `[reg]` or `[reg*k]`, returns the register
/// (or the rip/eip marker), scale, and whether the scale was explicit.
fn chunk_reg(chunk: &[GTok], aliases: &RegAliases) -> Option<(TermReg, u8, bool)> {
    let name_of = |tok: &GTok| -> Option<String> {
        match tok {
            GTok::Reg(n) => Some(n.clone()),
            GTok::Ident(n) => Some(n.to_ascii_lowercase()),
            _ => None,
        }
    };
    let (name, scale, explicit) = match chunk {
        [tok] => (name_of(tok)?, 1u8, false),
        [tok, GTok::Star, GTok::Int(k)] if matches!(*k, 1 | 2 | 4 | 8) => (name_of(tok)?, *k as u8, true),
        [GTok::Int(k), GTok::Star, tok] if matches!(*k, 1 | 2 | 4 | 8) => (name_of(tok)?, *k as u8, true),
        _ => {
            // Product of integer factors times one register
            // (`2*2*%ecx`, `4*%ecx`).
            let mut prod: i64 = 1;
            let mut rn: Option<String> = None;
            let mut expect_factor = true;
            let mut good = true;
            for tok in chunk {
                match tok {
                    GTok::Star if !expect_factor => expect_factor = true,
                    GTok::Int(k) if expect_factor => {
                        prod *= *k;
                        expect_factor = false;
                    }
                    t if expect_factor => {
                        if rn.is_some() {
                            good = false;
                            break;
                        }
                        rn = name_of(t);
                        expect_factor = false;
                    }
                    _ => {
                        good = false;
                        break;
                    }
                }
            }
            if !good || expect_factor || !matches!(prod, 1 | 2 | 4 | 8) {
                return None;
            }
            (rn?, prod as u8, true)
        }
    };
    if let Some(&r) = aliases.get(name.as_str()) {
        return Some((TermReg::Reg(r), scale, explicit));
    }
    if name == regs::RIP {
        return Some((TermReg::Rip, scale, explicit));
    }
    if name == "eip" {
        return Some((TermReg::Eip, scale, explicit));
    }
    if name == "eiz" || name == "riz" {
        return Some((TermReg::Eiz(name == "eiz"), scale, explicit));
    }
    regs::lookup(&name).map(|r| (TermReg::Reg(r as i32), scale, explicit))
}

fn parse_intel_bracket(t: &mut GToks, lineno: usize, numlabels: &NumLabels, aliases: &RegAliases, equ_defs: &EquDefs, seg_in: i32, mem_size: Option<u64>, far: bool, implied_addr32: &mut bool) -> Result<Operand, String> {
    t.bump(); // [
    let start = t.pos;
    let mut depth = 1i32;
    let mut end = start;
    while end < t.g.len() {
        match &t.g[end] {
            GTok::Punct("[") => depth += 1,
            GTok::Punct("]") => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            _ => {}
        }
        end += 1;
    }
    if depth != 0 {
        return Err("unbalanced `[`".into());
    }
    let mut inner: &[GTok] = &t.g[start..end];
    t.pos = end + 1;
    let mut seg = seg_in;
    if inner.len() >= 2 && matches!(&inner[1], GTok::Punct(":")) {
        let segname = match &inner[0] {
            GTok::Ident(n) => Some(n.to_ascii_lowercase()),
            GTok::Reg(n) => Some(n.clone()),
            _ => None,
        };
        if let Some(sn) = segname
            && SEG_REGS.contains(&sn.as_str())
        {
            seg = regs::lookup(&sn).expect("segment register name") as i32;
            inner = &inner[2..];
        }
    }
    // Split into signed terms at top-level +/-.
    let mut terms: Vec<(bool, &[GTok])> = Vec::new();
    let mut sign = false;
    let mut term_start = 0usize;
    if matches!(inner.first(), Some(GTok::Punct("-")) | Some(GTok::Punct("+"))) {
        sign = matches!(inner.first(), Some(GTok::Punct("-")));
        term_start = 1;
    }
    let mut depth = 0i32;
    for i in term_start..inner.len() {
        match &inner[i] {
            GTok::Punct("(") | GTok::Punct("[") => depth += 1,
            GTok::Punct(")") | GTok::Punct("]") => depth -= 1,
            GTok::Punct("+") | GTok::Punct("-") if depth == 0 && i > term_start => {
                terms.push((sign, &inner[term_start..i]));
                sign = matches!(&inner[i], GTok::Punct("-"));
                term_start = i + 1;
            }
            _ => {}
        }
    }
    terms.push((sign, &inner[term_start..]));

    let mut base: Option<i32> = None;
    let mut index: Option<(i32, u8)> = None;
    let mut rel = false;
    let mut saw_eip = false;
    let mut force_sib = false;
    let mut eiz_scale: u8 = 1;
    let mut disp = Expr::Int(0);
    for (minus, chunk) in terms {
        if chunk.is_empty() {
            continue;
        }
        // A lone name equated to `reg + const` (`.equ r, edx + 4`
        // then `[r]`): expand to the register term plus displacement.
        if !minus
            && base.is_none()
            && index.is_none()
            && !rel
            && !saw_eip
            && let [GTok::Ident(cname)] = chunk
            && let Some(Expr::Add(a, b)) = equ_defs.get(cname.as_str())
            && let Some((regname, konst)) = match (a.as_ref(), b.as_ref()) {
                (Expr::Sym(s), Expr::Int(c)) => Some((s.clone(), *c)),
                (Expr::Int(c), Expr::Sym(s)) => Some((s.clone(), *c)),
                _ => None,
            }
            && let Some(r) = regs::lookup(regname.strip_prefix('%').unwrap_or(&regname))
        {
            if is_gpr32(r) {
                *implied_addr32 = true;
            }
            base = Some(r as i32);
            disp = Expr::Add(Box::new(disp), Box::new(Expr::Int(konst)));
            continue;
        }
        if let Some((treg, k, explicit_scale)) = chunk_reg(chunk, aliases) {
            if minus {
                return Err("cannot subtract a register in an effective address".into());
            }
            match treg {
                TermReg::Rip => {
                    if base.is_some() || index.is_some() || rel || saw_eip {
                        return Err("invalid effective address with %rip base".into());
                    }
                    rel = true;
                }
                TermReg::Eip => {
                    if base.is_some() || index.is_some() || rel || saw_eip {
                        return Err("invalid effective address with %eip base".into());
                    }
                    saw_eip = true;
                    rel = true;
                    *implied_addr32 = true;
                }
                TermReg::Eiz(is32) => {
                    if index.is_some() {
                        return Err("too many registers in effective address".into());
                    }
                    force_sib = true;
                    eiz_scale = k;
                    if is32 {
                        *implied_addr32 = true;
                    }
                }
                TermReg::Reg(r) => {
                    if is_gpr32(r as usize) {
                        *implied_addr32 = true;
                    }
                    if k > 1 || explicit_scale || (base.is_some() && index.is_none()) {
                        if index.is_some() {
                            return Err("too many registers in effective address".into());
                        }
                        index = Some((r, k));
                    } else if base.is_none() {
                        base = Some(r);
                    } else {
                        return Err("too many registers in effective address".into());
                    }
                }
            }
        } else {
            let mut ct = GToks { g: chunk, pos: 0 };
            let e = ct.expr(lineno, numlabels)?;
            disp = if minus {
                Expr::Sub(Box::new(disp), Box::new(e))
            } else {
                Expr::Add(Box::new(disp), Box::new(e))
            };
        }
    }
    Ok(intel_mem_operand(seg, base, index, disp, mem_size, far, rel, force_sib, eiz_scale))
}

pub(crate) fn parse_intel_operand(t: &mut GToks, lineno: usize, numlabels: &NumLabels, aliases: &RegAliases, equ_defs: &EquDefs, branch: bool, suffix_size: Option<u64>, implied_addr32: &mut bool) -> Result<Operand, String> {
    let mut seg: i32 = -1;
    let mut mem_size = suffix_size;
    let mut far = false;
    let mut bcst = false;
    loop {
        match t.g.get(t.pos) {
            Some(GTok::Ident(name)) => {
                let lower = name.to_ascii_lowercase();
                if lower == "bcst" {
                    bcst = true;
                    t.bump();
                    continue;
                }
                if let Some((_, bits)) = INTEL_SIZES.iter().find(|(p, _)| *p == lower) {
                    mem_size = Some(*bits);
                    // `call dword ptr [...]` / `fword ptr` are far
                    // forms in Intel syntax (word ptr stays near).
                    if branch && matches!(lower.as_str(), "dword" | "fword") {
                        far = true;
                    }
                    t.bump();
                    if matches!(t.g.get(t.pos), Some(GTok::Ident(n)) if n.eq_ignore_ascii_case("ptr")) {
                        t.bump();
                    }
                    continue;
                }
                if lower == "ptr" {
                    t.bump();
                    continue;
                }
                if lower == "flat" && matches!(t.g.get(t.pos + 1), Some(GTok::Punct(":"))) {
                    t.bump();
                    t.bump();
                    continue;
                }
                if SEG_REGS.contains(&lower.as_str()) && matches!(t.g.get(t.pos + 1), Some(GTok::Punct(":"))) {
                    seg = regs::lookup(&lower).expect("segment register name") as i32;
                    t.bump();
                    t.bump();
                    continue;
                }
                if let Some(&r) = aliases.get(name.as_str())
                    && SEG_REGS.contains(&regs::info(r as usize).name)
                    && matches!(t.g.get(t.pos + 1), Some(GTok::Punct(":")))
                {
                    seg = r;
                    t.bump();
                    t.bump();
                    continue;
                }
                if lower == "short" || lower == "near" {
                    t.bump();
                    continue;
                }
                if lower == "far" {
                    far = true;
                    t.bump();
                    if matches!(t.g.get(t.pos), Some(GTok::Ident(n)) if n.eq_ignore_ascii_case("ptr")) {
                        t.bump();
                    }
                    continue;
                }
                break;
            }
            Some(GTok::Reg(name)) if SEG_REGS.contains(&name.as_str()) && matches!(t.g.get(t.pos + 1), Some(GTok::Punct(":"))) => {
                seg = regs::lookup(name).expect("segment register name") as i32;
                t.bump();
                t.bump();
                continue;
            }
            _ => break,
        }
    }
    if matches!(t.g.get(t.pos), Some(GTok::Punct("["))) {
        // A broadcast size word (`dword bcst [...]`) sizes the element,
        // not the memory operand the template matches on.
        let eff_size = if bcst { None } else { mem_size };
        let mut o = parse_intel_bracket(t, lineno, numlabels, aliases, equ_defs, seg, eff_size, far, implied_addr32)?;
        // Adjacent bracket groups (`[si][bx]`): merge the registers
        // of each group into one base/index/scale operand.
        while matches!(t.g.get(t.pos), Some(GTok::Punct("["))) {
            let o2 = parse_intel_bracket(t, lineno, numlabels, aliases, equ_defs, -1, eff_size, far, implied_addr32)?;
            if o.eaflags & eaf::REL != 0 || o2.eaflags & eaf::REL != 0 {
                return Err("invalid effective address".into());
            }
            let mut regs: Vec<(i32, u8)> = Vec::new();
            if o.basereg >= 0 {
                regs.push((o.basereg, 1));
            }
            if o.indexreg >= 0 {
                regs.push((o.indexreg, o.scale));
            }
            if o2.basereg >= 0 {
                regs.push((o2.basereg, 1));
            }
            if o2.indexreg >= 0 {
                regs.push((o2.indexreg, o2.scale));
            }
            if regs.len() > 2 {
                return Err("too many registers in effective address".into());
            }
            // Canonicalize a 16-bit si/di + bx/bp pair to base+index.
            if regs.len() == 2 {
                let v = |r: i32| regs::val(r as usize);
                if matches!(v(regs[0].0), 6 | 7) && matches!(v(regs[1].0), 3 | 5) {
                    regs.swap(0, 1);
                }
            }
            o.basereg = regs.first().map(|r| r.0).unwrap_or(-1);
            o.indexreg = regs.get(1).map(|r| r.0).unwrap_or(-1);
            o.scale = regs.get(1).map(|r| r.1).unwrap_or(1);
            if o.indexreg >= 0
                && let Some(i) = regs.get(1).map(|r| r.0)
                && regs::flags(i as usize) & op::REG_CLASS_RM_ZMM != 0
            {
                o.ty |= op::ZMEM;
            }
            o.ty |= o2.ty;
            if o.seg < 0 {
                o.seg = o2.seg;
            }
            o.eaflags |= o2.eaflags;
            if let (Some(d1), Some(d2)) = (&o.disp, &o2.disp) {
                o.disp = Some(Expr::Add(Box::new(d1.clone()), Box::new(d2.clone())));
            }
        }
        o.bcast |= bcst;
        return Ok(o);
    }
    if matches!(t.g.get(t.pos), Some(GTok::Imm)) {
        if seg != -1 {
            return Err("segment override on an immediate operand".into());
        }
        t.bump();
        let mut o = Operand::imm(t.expr(lineno, numlabels)?);
        if let Some(b) = mem_size {
            o.ty |= b;
        }
        return Ok(o);
    }
    if let Some(GTok::Reg(name)) = t.g.get(t.pos).cloned() {
        if seg != -1 {
            return Err("segment override on a register operand".into());
        }
        let r = regs::lookup(&name).ok_or_else(|| format!("unknown register `%{name}'"))?;
        t.bump();
        return Ok(Operand::reg(r as i32, regs::flags(r)));
    }
    if let Some(GTok::Ident(name)) = t.g.get(t.pos).cloned() {
        let lower = name.to_ascii_lowercase();
        if lower == "st" {
            if seg != -1 {
                return Err("segment override on a register operand".into());
            }
            t.bump();
            let mut n = 0i64;
            if t.eat_punct("(") {
                match t.bump() {
                    Some(GTok::Int(k)) => n = *k,
                    _ => return Err("expected x87 register number in `st(...)'".into()),
                }
                if !t.eat_punct(")") {
                    return Err("expected `)' after x87 register number".into());
                }
            }
            let rname = format!("st{n}");
            let r = regs::lookup(&rname).ok_or_else(|| format!("unknown register `{rname}'"))?;
            return Ok(Operand::reg(r as i32, regs::flags(r)));
        }
        if lower == "offset" {
            if seg != -1 {
                return Err("segment override on an immediate operand".into());
            }
            t.bump();
            // `offset flat:symbol`: a segment designator may follow.
            if matches!(t.g.get(t.pos), Some(GTok::Ident(n)) if n.eq_ignore_ascii_case("flat") || SEG_REGS.contains(&n.to_ascii_lowercase().as_str()))
                && matches!(t.g.get(t.pos + 1), Some(GTok::Punct(":")))
            {
                t.bump();
                t.bump();
            }
            let mut o = Operand::imm(t.expr(lineno, numlabels)?);
            if let Some(b) = mem_size {
                o.ty |= b;
            }
            return Ok(o);
        }
        if let Some(r) = regs::lookup(&lower) {
            if seg != -1 {
                return Err("segment override on a register operand".into());
            }
            t.bump();
            return Ok(Operand::reg(r as i32, regs::flags(r)));
        }
        if let Some(&r) = aliases.get(name.as_str()) {
            if seg != -1 {
                return Err("segment override on a register operand".into());
            }
            t.bump();
            return Ok(Operand::reg(r, regs::flags(r as usize)));
        }
    }
    // Bare expression: a symbolic expression is an absolute memory
    // operand (or a branch target); a constant is an immediate.
    let e = t.expr(lineno, numlabels)?;
    // `expr[base,...]` displacement-before-bracket form
    // (`lea edx, 0b - .Lorg[ecx]` in Intel syntax).
    if !branch && matches!(t.peek(), Some(GTok::Punct("["))) {
        let eff_size = if bcst { None } else { mem_size };
        let mut o = parse_intel_bracket(t, lineno, numlabels, aliases, equ_defs, seg, eff_size, far, implied_addr32)?;
        let inner = o.disp.take().unwrap_or(Expr::Int(0));
        o.disp = Some(Expr::Add(Box::new(e), Box::new(inner)));
        // Adjacent bracket groups (`expr[ecx][4]`): merge registers
        // and displacements like the bracket-first form.
        while matches!(t.peek(), Some(GTok::Punct("["))) {
            let o2 = parse_intel_bracket(t, lineno, numlabels, aliases, equ_defs, seg, eff_size, far, implied_addr32)?;
            if o2.basereg >= 0 && o.basereg < 0 && o.indexreg < 0 {
                o.basereg = o2.basereg;
            } else if o2.basereg >= 0 && o.indexreg < 0 {
                o.indexreg = o2.basereg;
                o.scale = o2.scale;
            }
            if o2.indexreg >= 0 && o.indexreg < 0 {
                o.indexreg = o2.indexreg;
                o.scale = o2.scale;
            }
            if let Some(d2) = &o2.disp {
                o.disp = Some(Expr::Add(Box::new(o.disp.take().unwrap_or(Expr::Int(0))), Box::new(d2.clone())));
            }
            if o2.seg >= 0 && o.seg < 0 {
                o.seg = o2.seg;
            }
        }
        o.bcast |= bcst;
        return Ok(o);
    }
    if seg != -1 {
        // `ds:foo` / `ds:0x1234`: absolute memory with an override.
        return Ok(intel_mem_operand(seg, None, None, e, mem_size, far, false, false, 1));
    }
    if branch && !far {
        let mut o = Operand::imm(e);
        if let Some(b) = mem_size {
            o.ty |= b;
        }
        Ok(o)
    } else if is_address_expr(&e)
        && !(matches!(&e, Expr::Sym(name) if equ_defs.get(name).is_some_and(|d| const_eval(d).is_some())))
    {
        // A bare name equated to a constant (`.equ r, -2` then
        // `mov eax, r`) is an immediate, not a memory operand.
        Ok(intel_mem_operand(seg, None, None, e, mem_size, far, false, false, 1))
    } else {
        let mut o = Operand::imm(e);
        if let Some(b) = mem_size {
            o.ty |= b;
        }
        Ok(o)
    }
}

/// Consumes EVEX decorator groups (`{k2}`, `{z}`, `{1to16}`, `{rn-sae}`)
/// following an operand, recording them on the operand.
pub(crate) fn parse_evex_decorators(t: &mut GToks, operand: &mut Operand) -> Result<Option<u32>, String> {
    // A `:dN` suffix (`{1to8:d8}`) returns its compressed-displacement
    // shift for the `.insn` caller; normal instructions ignore it.
    let mut disp_shift: Option<u32> = None;
    while t.eat_punct("{") {
        // `{:dN}` / `{:uN}` size hints carry no encoding of their own
        // in a normal instruction (the tuple type decides scaling).
        if matches!(t.g.get(t.pos), Some(GTok::Punct(":"))) {
            t.bump();
            match t.bump() {
                Some(GTok::Ident(_)) => {}
                other => return Err(format!("unexpected token in EVEX decorator: {other:?}")),
            }
            if !t.eat_punct("}") {
                return Err("expected `}' in EVEX decorator".into());
            }
            continue;
        }
        loop {
            match t.bump().cloned() {
                Some(GTok::Punct("}")) => break,
                Some(GTok::Reg(name)) => {
                    let r = regs::lookup(&name).ok_or_else(|| format!("unknown register `%{name}'"))?;
                    operand.mask = r as i32;
                }
                Some(GTok::Punct(":")) => {
                    match t.bump().cloned() {
                        Some(GTok::Ident(hint)) => {
                            if let Some(n) = hint.strip_prefix('d').and_then(|s| s.parse::<u32>().ok()) {
                                disp_shift = Some(match n {
                                    1 => 0,
                                    2 => 1,
                                    4 => 2,
                                    8 => 3,
                                    16 => 4,
                                    32 => 5,
                                    64 => 6,
                                    other => return Err(format!("invalid displacement size {other}")),
                                });
                            }
                        }
                        other => return Err(format!("unexpected token in EVEX decorator: {other:?}")),
                    }
                }
                Some(GTok::Punct(",")) => {}
                Some(GTok::Ident(name)) if name.eq_ignore_ascii_case("dfv") => {
                    if !t.eat_punct("=") {
                        return Err("expected `=' after `dfv' in EVEX decorator".into());
                    }
                    loop {
                        if matches!(t.g.get(t.pos), Some(GTok::Punct("}"))) {
                            break;
                        }
                        match t.bump().cloned() {
                            Some(GTok::Ident(flag)) => {
                                operand.dfv |= match flag.to_ascii_lowercase().as_str() {
                                    "of" => 8,
                                    "sf" => 4,
                                    "zf" => 2,
                                    "cf" => 1,
                                    _ => return Err(format!("unknown DFV flag `{flag}'")),
                                };
                            }
                            other => return Err(format!("expected DFV flag in EVEX decorator, got {other:?}")),
                        }
                        if matches!(t.g.get(t.pos), Some(GTok::Punct(","))) {
                            let next_is_assign = matches!(t.g.get(t.pos + 1), Some(GTok::Ident(_)))
                                && matches!(t.g.get(t.pos + 2), Some(GTok::Punct("=")));
                            if next_is_assign {
                                break;
                            }
                            t.bump();
                            continue;
                        }
                        break;
                    }
                }
                Some(GTok::Ident(name)) if name == "z" => operand.zero = true,
                Some(GTok::Ident(name)) if name == "sae" => operand.sae = true,
                Some(GTok::Ident(name)) if name.starts_with("1to") => {
                    operand.bcast = true;
                    operand.bcast_n = name[3..].parse().unwrap_or(0);
                }
                Some(GTok::Ident(name)) if name.len() >= 2 && name.starts_with('k') && name[1..].bytes().all(|b| b.is_ascii_digit()) => {
                    let r = regs::lookup(&name).ok_or_else(|| format!("unknown register `{name}'"))?;
                    operand.mask = r as i32;
                }
                Some(GTok::Ident(name)) => {
                    let rc = match name.as_str() {
                        "rn" => 0,
                        "rd" => 1,
                        "ru" => 2,
                        "rz" | "tz" => 3,
                        _ => return Err(format!("unknown EVEX decorator `{{{name}}}'")),
                    };
                    if !t.eat_punct("-") {
                        return Err(format!("expected `-sae' after `{{{name}'"));
                    }
                    match t.bump() {
                        Some(GTok::Ident(s)) if s == "sae" => {}
                        _ => return Err("expected `sae' in rounding decorator".into()),
                    }
                    operand.round = rc;
                    operand.sae = true;
                }
                other => return Err(format!("unexpected token in EVEX decorator: {other:?}")),
            }
        }
    }
    Ok(disp_shift)
}

/// Whether the balanced group opening at `start` holds a register
/// token: `(%rsi)` is a base group, `(a + b)` a grouped displacement.
fn group_holds_reg(g: &[GTok], start: usize, noprefix: bool, arch: &str, bits: u8, aliases: &RegAliases) -> bool {
    let mut depth = 0usize;
    for t in &g[start..] {
        match t {
            GTok::Punct("(") => depth += 1,
            GTok::Punct(")") => {
                depth -= 1;
                if depth == 0 {
                    return false;
                }
            }
            GTok::Reg(_) if depth == 1 => return true,
            GTok::Ident(name) if depth == 1 && aliases.contains_key(name.as_str()) => return true,
            GTok::Ident(name) if depth == 1 && noprefix => {
                let lower = name.to_ascii_lowercase();
                if matches!(lower.as_str(), "rip" | "eip" | "riz" | "eiz") || noprefix_reg(&lower, bits, arch).is_some() {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}
