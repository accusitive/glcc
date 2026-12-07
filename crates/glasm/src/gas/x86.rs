//! x86-64 GAS operands and AT&T-to-Intel instruction translation.

use super::GTok;
use super::cursor::GToks;
use super::labels::NumLabels;
use super::stmt::RegAliases;
use crate::expr::Expr;
use crate::insn::{DataItem, Operand, Stmt, X86Insn, eaf, op};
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

/// Far-jump suffix → offset field size (None: not an ljmp form).
pub(crate) fn ljmp_off_size(word: &str) -> Option<u8> {
    match word {
        "ljmp" | "ljmpq" | "ljmpl" => Some(4),
        "ljmpw" => Some(2),
        _ => None,
    }
}

/// `ljmpl $seg, $off`: the direct far jump `EA <off> <seg>`, emitted
/// as raw data (the encoder has no ptr16:N colon-operand form).
pub(crate) fn parse_ljmp(g: &[GTok], line_no: u32, lineno: usize, numlabels: &NumLabels) -> Result<Vec<Stmt>, String> {
    let GTok::Ident(word) = &g[0] else {
        return Err("expected ljmp".into());
    };
    let off_size = ljmp_off_size(word).unwrap();
    let mut t = GToks { g: &g[1..], pos: 0 };
    // `ljmpl *operand`: indirect far jump through memory or a register.
    // Reuse the ordinary `jmp` operand parser and select the far form
    // through the operand's FAR flag (`FF /5`).
    if matches!(t.g.get(t.pos), Some(GTok::Star)) {
        let mut toks = vec![GTok::Ident("jmp".to_string())];
        toks.extend_from_slice(&g[1..]);
        let mut stmt = parse_x86_insn(&toks, line_no, lineno, numlabels, &RegAliases::new())?;
        if let Stmt::Insn(crate::arch::Insn::X86(insn)) = &mut stmt {
            for operand in &mut insn.operands {
                operand.ty |= op::FAR;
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
    Ok(vec![
        d(1, Expr::Int(0xea)),
        d(off_size, off),
        d(2, seg),
    ])
}

// ---------------------------------------------------------------------
// Instruction translation (AT&T -> internal Intel-shaped operands)
// ---------------------------------------------------------------------

struct GasInsn {
    /// nasm mnemonic.
    intel: &'static str,
    /// Size bits (op::BITS*) applied to memory operands.
    mem_size: Option<u64>,
    /// Extra size applied to the first (source) operand of movzx/movsx.
    src_size: Option<u64>,
    /// x87 p-forms keep GAS operand order.
    keep_order: bool,
}

fn translate_mnemonic(mn: &str) -> Option<GasInsn> {
    fn insn(intel: &'static str, mem_size: Option<u64>, src_size: Option<u64>, keep_order: bool) -> Option<GasInsn> {
        Some(GasInsn {
            intel,
            mem_size,
            src_size,
            keep_order,
        })
    }
    // Two-part forms: movzXY / movsXY (movzbl, movswq, ...). Single
    // suffixes (movsb/movsw/movsl/movsq string ops) fall through.
    if let Some(rest) = mn.strip_prefix("movz") {
        if rest.len() >= 2 {
            let (src, dst) = parse_two_suffixes(rest);
            return insn("movzx", Some(dst), Some(src), false);
        }
    }
    if let Some(rest) = mn.strip_prefix("movs") {
        if matches!(rest.as_bytes().first(), Some(b'b') | Some(b'w') | Some(b'l') | Some(b'q')) && rest.len() >= 2 {
            let (src, dst) = parse_two_suffixes(rest);
            return insn("movsx", Some(dst), Some(src), false);
        }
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
    // Integer forms take precedence over same-named SSE mnemonics
    // (movq the SSE move vs movq the integer alias).
    if let Some((base, size)) = strip_size_suffix(mn) {
        if crate::parse::opcode_index(base).is_some() {
            let keep = false;
            return insn(leak(base), Some(size), None, keep);
        }
    }
    if crate::parse::opcode_index(mn).is_some() {
        return insn(leak(mn), None, None, false);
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
    let (base, suffix) = mn.split_at(mn.len().checked_sub(1)?);
    let integer = matches!(base, "fild" | "fist" | "fistp" | "fisttp");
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

fn is_branch_mnemonic(intel: &str) -> bool {
    if intel == "jmp" || intel == "call" {
        return true;
    }
    // Conditional branches: jcc (jne, jb, ...) but not jmpq-style names.
    intel.len() <= 3 && intel.starts_with('j') && crate::parse::opcode_index(intel).is_some()
}

/// Register names usable as `%seg:` memory-operand overrides.
const SEG_REGS: [&str; 6] = ["es", "cs", "ss", "ds", "fs", "gs"];

/// Shift/rotate mnemonics accepting the one-operand (shift by one)
/// form in GAS.
const SHIFT_MNEMONICS: [&str; 8] = ["shl", "shr", "sal", "sar", "rol", "ror", "rcl", "rcr"];

pub fn parse_x86_insn(g: &[GTok], line_no: u32, lineno: usize, numlabels: &NumLabels, aliases: &RegAliases) -> Result<Stmt, String> {
    // Split off instruction prefixes (lock/rep/...).
    let mut idx = 0;
    let mut prefixes = Vec::new();
    while let Some(GTok::Ident(word)) = g.get(idx) {
        match word.as_str() {
            "lock" | "rep" | "repe" | "repz" | "repne" | "repnz" | "bnd" | "xacquire" | "xrelease" => {
                prefixes.push(word.clone());
                idx += 1;
            }
            _ => break,
        }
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
    let Some(gas_insn) = translate_mnemonic(&mn) else {
        return Err(format!("unknown or unsupported instruction `{mn}'"));
    };
    let GasInsn {
        intel,
        mem_size,
        src_size,
        keep_order,
    } = gas_insn;
    let mut opcode = crate::parse::opcode_index(intel).ok_or_else(|| format!("unknown instruction `{intel}'"))?;
    let branch = is_branch_mnemonic(intel);

    let mut t = GToks { g: &g[idx + 1..], pos: 0 };
    let mut gas_operands: Vec<Operand> = Vec::new();
    if t.pos < t.g.len() {
        loop {
            // Segment override: `%fs:` / `%gs:` ahead of a memory operand.
            let mut seg: i32 = -1;
            if let (Some(GTok::Reg(name)), Some(GTok::Punct(":"))) = (t.g.get(t.pos), t.g.get(t.pos + 1))
                && SEG_REGS.contains(&name.as_str())
            {
                let r = regs::lookup(name).expect("segment register name");
                seg = r as i32;
                t.bump();
                t.bump();
            }
            // The lexer emits `*` as GTok::Star, not Punct.
            let indirect = if matches!(t.g.get(t.pos), Some(GTok::Star)) {
                t.bump();
                true
            } else {
                t.eat_punct("*")
            };
            let operand = if matches!(t.g.get(t.pos), Some(GTok::Imm)) {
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
                let r = regs::lookup(name).ok_or_else(|| format!("unknown register `%{name}'"))?;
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
            } else {
                // Memory: `expr(base,index,scale)` or a bare displacement.
                let had_paren = matches!((t.g.get(t.pos), find_paren(t.g, t.pos)), (_, Some(_)));
                // A leading `(` opens either the base group (`(%rsi)`,
                // `(a+b)(%rip)`'s trailing base) or a grouped
                // displacement (`(a + b)(%rip)`); a group holding a
                // register is the base.
                let disp = if matches!(t.g.get(t.pos), Some(GTok::Punct("("))) && !group_holds_reg(t.g, t.pos) {
                    t.paren_group(lineno, numlabels)?
                } else {
                    t.expr_ex(lineno, numlabels, false)?
                };
                let mut base: Option<i32> = None;
                let mut index: Option<i32> = None;
                let mut scale: u8 = 1;
                let mut rel = false;
                if had_paren {
                    if !t.eat_punct("(") {
                        return Err("expected `('".into());
                    }
                    if matches!(t.g.get(t.pos), Some(GTok::Reg(_))) {
                        let Some(GTok::Reg(bname)) = t.bump() else { unreachable!() };
                        if bname == regs::RIP {
                            rel = true;
                        } else {
                            let r = regs::lookup(bname).ok_or_else(|| format!("unknown register `%{bname}'"))?;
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
                            base = Some(r);
                        }
                    }
                    if t.eat_punct(",") {
                        if matches!(t.g.get(t.pos), Some(GTok::Reg(_))) {
                            let Some(GTok::Reg(iname)) = t.bump() else { unreachable!() };
                            let r = regs::lookup(iname).ok_or_else(|| format!("unknown register `%{iname}'"))?;
                            index = Some(r as i32);
                        } else if let Some(GTok::Ident(name)) = t.g.get(t.pos)
                            && let Some(&r) = aliases.get(name.as_str())
                        {
                            t.bump();
                            index = Some(r);
                        }
                        if t.eat_punct(",") {
                            match t.bump() {
                                Some(GTok::Int(k)) => {
                                    if !matches!(k, 1 | 2 | 4 | 8) {
                                        return Err(format!("invalid scale {k}"));
                                    }
                                    scale = *k as u8;
                                }
                                _ => return Err("expected scale".into()),
                            }
                        }
                    }
                    if !t.eat_punct(")") {
                        return Err("expected `)'".into());
                    }
                }

                // Jump targets are immediates; everything else is memory.
                // Bare displacement on a data instruction is rip-relative,
                // matching GAS in 64-bit mode; `*sym` is absolute.
                if branch && !indirect && base.is_none() && index.is_none() && !rel {
                    gas_operands.push(Operand::imm(disp));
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
                let rel = rel || (base.is_none() && index.is_none() && !indirect && !rel && !had_paren && false);
                let is_rip_rel = rel || (base.is_none() && index.is_none() && !indirect);
                let eaflags = if is_rip_rel && !indirect { eaf::REL } else { 0 };
                let mut operand = Operand {
                    ty,
                    basereg: -1,
                    indexreg: -1,
                    scale,
                    seg,
                    disp: Some(disp),
                    imm: None,
                    eaflags,
                };
                if let Some(b) = base {
                    operand.ty &= regs::flags(b as usize) | !op::RN_L16;
                    operand.basereg = b;
                }
                if let Some(i) = index {
                    operand.ty &= regs::flags(i as usize) | !op::RN_L16;
                    operand.indexreg = i;
                }
                if operand.ty & op::SIZE_MASK == 0 {
                    operand.ty |= op::RM_SEL;
                }
                operand
            };
            gas_operands.push(operand);
            if !t.eat_punct(",") {
                break;
            }
        }
        if t.pos < t.g.len() {
            return Err(format!("unexpected token after operands: {:?}", t.g[t.pos]));
        }
    }

    // One-operand shifts (`shrl %edx`) shift by one in GAS: fill the
    // missing immediate ahead of the r/m operand.
    if SHIFT_MNEMONICS.contains(&intel) && gas_operands.len() == 1 {
        gas_operands.insert(0, Operand::imm(Expr::Int(1)));
    }

    let mut operands = gas_operands;
    if !keep_order {
        operands.reverse();
    }

    // `movq` with a vector operand is the SSE move, not the integer
    // alias (`movq 0x00(%rdx),%xmm6`).
    if mn == "movq" && operands.iter().any(|o| o.ty & op::REGISTER != 0 && o.ty & op::REG_CLASS_VECTOR != 0)
        && let Some(sse) = crate::parse::opcode_index("movq")
    {
        opcode = sse;
    }

    Ok(Stmt::Insn(crate::arch::Insn::X86(X86Insn {
        opcode,
        prefixes,
        operands,
        line: line_no,
    })))
}

/// Whether a `(` follows at or after `pos` before the operand ends.
fn find_paren(g: &[GTok], pos: usize) -> Option<usize> {
    for (i, t) in g.iter().enumerate().skip(pos) {
        match t {
            GTok::Punct("(") => return Some(i),
            GTok::Punct(",") => return None,
            _ => {}
        }
    }
    None
}

/// Whether the balanced group opening at `start` holds a register
/// token: `(%rsi)` is a base group, `(a + b)` a grouped displacement.
fn group_holds_reg(g: &[GTok], start: usize) -> bool {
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
            _ => {}
        }
    }
    false
}
