//! Directive and section parsing.

use super::GTok;
use super::cursor::GToks;
use super::labels::NumLabels;
use crate::arch::Arch;
use crate::expr::Expr;
use crate::insn::{DataItem, Operand, RawRm, Stmt, op};
use crate::regs;

// ---------------------------------------------------------------------
// Directives
// ---------------------------------------------------------------------

const IGNORED_DIRECTIVES: &[&str] = &[
    "file",
    "ident",
    "type",
    "extern",
    "end",
    "appfile",
    "appline",
    "line",
    "loc",
    "eject",
    "psize",
    "noformat",
    "nolist",
    "list",
    "title",
    "sbttl",
    "version",
    "warn",
    "err",
    "print",
    "pushsection_nop",
    "stabn",
    "stabs",
    "stabd",
    // Feature-selection toggles with no encoding effect here: the
    // `.allow_index_reg` relaxation and SSE/operand checks.
    "allow_index_reg",
    "cpu",
    "arch_extension",
    "variant_pcs",
    "sse_check",
    "operand_check",
    "noopt",
    "bundle_align_mode",
    // PowerPC `.machine "power8"` CPU selection (no encoding effect).
    "machine",
];

/// `.word` is 2 bytes on x86 and 4 bytes on the fixed-width ISAs, like
/// GNU as.
fn data_directives(arch: Arch) -> &'static [(&'static str, u8)] {
    match arch {
        Arch::X86_64 => &[
            ("byte", 1),
            ("half", 2),
            ("word", 2),
            ("short", 2),
            ("value", 2),
            ("2byte", 2),
            ("long", 4),
            ("int", 4),
            ("4byte", 4),
            ("quad", 8),
            ("8byte", 8),
        ],
        // GNU as calls the 2-byte directive `.hword` on AArch64 and
        // `.half` on RISC-V.
        Arch::Aarch64 => &[
            ("byte", 1),
            ("hword", 2),
            ("half", 2),
            ("short", 2),
            ("value", 2),
            ("word", 4),
            ("long", 4),
            ("int", 4),
            ("inst", 4),
            ("quad", 8),
            ("xword", 8),
        ],
        // RISC-V: `.dword` is the 8-byte directive (kernel .S files
        // spell it that way); sized `.1byte`/`.2byte` spellings too.
        Arch::Riscv32 | Arch::Riscv64 | Arch::Riscv64Soft => &[
            ("byte", 1),
            ("1byte", 1),
            ("2byte", 2),
            ("half", 2),
            ("hword", 2),
            ("short", 2),
            ("value", 2),
            ("word", 4),
            ("4byte", 4),
            ("long", 4),
            ("int", 4),
            ("dword", 8),
            ("quad", 8),
            ("8byte", 8),
            ("llong", 8),
            ("xword", 8),
        ],
        _ => &[
            ("byte", 1),
            ("half", 2),
            ("hword", 2),
            ("short", 2),
            ("value", 2),
            ("word", 4),
            ("long", 4),
            ("int", 4),
            ("quad", 8),
            ("llong", 8),
            ("xword", 8),
        ],
    }
}

/// 80-bit x87 extended encoding of an f64 value (10 bytes LE):
/// 64-bit mantissa with explicit integer bit, biased exponent.
fn f80_bytes(v: f64) -> [u8; 10] {
    let bits = v.to_bits();
    let sign = ((bits >> 63) & 1) as u16;
    let exp = ((bits >> 52) & 0x7ff) as i64;
    let mant = bits & ((1u64 << 52) - 1);
    let (mant64, exp80): (u64, i64) = if exp == 0x7ff {
        // Inf/NaN keep the explicit integer bit set.
        ((1u64 << 63) | (mant << 11), 0x7fff)
    } else if exp == 0 {
        if mant == 0 {
            (0, 0)
        } else {
            // Subnormal: normalize into 1.x form.
            let mut m = mant;
            let mut e = -1022i64;
            while m & (1u64 << 52) == 0 {
                m <<= 1;
                e -= 1;
            }
            (m << 11, e + 16383)
        }
    } else {
        ((1u64 << 63) | (mant << 11), exp - 1023 + 16383)
    };
    let mut out = [0u8; 10];
    out[..8].copy_from_slice(&mant64.to_le_bytes());
    out[8..].copy_from_slice(&(((sign << 15) | (exp80 as u16 & 0x7fff)).to_le_bytes()));
    out
}

fn const_int(e: &Expr) -> Option<i64> {
    match e {
        Expr::Int(v) => Some(*v),
        Expr::Neg(a) => const_int(a).map(|v| -v),
        Expr::Add(a, b) => Some(const_int(a)? + const_int(b)?),
        Expr::Sub(a, b) => Some(const_int(a)? - const_int(b)?),
        Expr::Mul(a, b) => Some(const_int(a)? * const_int(b)?),
        _ => None,
    }
}

/// One float-directive value (with optional sign) encoded at the
/// directive's bit width.
fn float_value_bytes(t: &mut GToks, name: &str, width: u32) -> Result<Vec<u8>, String> {
    let neg = t.eat_punct("-");
    if !neg {
        t.eat_punct("+");
    }
    match t.bump().cloned() {
        Some(GTok::FloatBits(hex, ndigits)) => {
            let shift = (width as i32 - 4 * ndigits as i32).max(0);
            let bits: u128 = if 4 * ndigits as u32 >= width {
                hex >> (4 * ndigits as u32 - width)
            } else {
                hex << shift
            };
            Ok(bits.to_le_bytes()[..(width / 8) as usize].to_vec())
        }
        Some(GTok::Float(v)) => Ok(float_encode(name, if neg { -v } else { v })),
        Some(GTok::Int(v)) => Ok(float_encode(name, if neg { -(v as f64) } else { v as f64 })),
        Some(GTok::Ident(id)) if id.eq_ignore_ascii_case("inf") || id.eq_ignore_ascii_case("infinity") => {
            Ok(float_encode(name, if neg { f64::NEG_INFINITY } else { f64::INFINITY }))
        }
        Some(GTok::Ident(id)) if id.eq_ignore_ascii_case("nan") || id.eq_ignore_ascii_case("qnan") => {
            // GAS NaN/QNaN at this width: exponent and mantissa all
            // ones (generated directly, not via an f64 round-trip).
            Ok(nan_pattern_bytes(name, width, neg, false))
        }
        Some(GTok::Ident(id)) if id.eq_ignore_ascii_case("snan") => {
            // Signaling NaN: all mantissa bits set except the quiet bit.
            Ok(nan_pattern_bytes(name, width, neg, true))
        }
        other => Err(format!("expected floating-point number, got {other:?}")),
    }
}

/// GAS NaN/SNaN bit pattern at a directive width (all exponent and
/// mantissa bits set, except the quiet bit for SNaN).
fn nan_pattern_bytes(name: &str, width: u32, neg: bool, snan: bool) -> Vec<u8> {
    let mut v: u128 = match (name, snan) {
        ("hfloat", true) => 0x7dff,
        ("bfloat16", true) => 0x7fbf,
        (_, true) => match width {
            32 => 0x7fbf_ffff,
            64 => 0x7ff7_ffff_ffff_ffff,
            _ => (0x7fffu128 << 64) | 0xbfff_ffff_ffff_ffff,
        },
        ("hfloat", false) | ("bfloat16", false) => 0x7fff,
        (_, false) => match width {
            32 => 0x7fff_ffff,
            64 => 0x7fff_ffff_ffff_ffff,
            _ => (0x7fffu128 << 64) | 0xffff_ffff_ffff_ffff,
        },
    };
    if neg {
        v |= 1u128 << (width - 1);
    }
    v.to_le_bytes()[..(width / 8) as usize].to_vec()
}

fn float_encode(name: &str, v: f64) -> Vec<u8> {
    // NaN payloads convert by truncation, not via an f32 cast
    // (which would quiet a signaling NaN).
    let bits = v.to_bits();
    if (bits >> 52) & 0x7ff == 0x7ff && bits & ((1u64 << 52) - 1) != 0 {
        let sign = ((bits >> 63) as u32) << 31;
        let mant = bits & ((1u64 << 52) - 1);
        return match name {
            "float" | "single" => (sign | 0x7f80_0000 | ((mant >> 29) as u32)).to_le_bytes().to_vec(),
            "double" => v.to_le_bytes().to_vec(),
            "hfloat" => f16_bits(v).to_le_bytes().to_vec(),
            "bfloat16" => bf16_bits(v).to_le_bytes().to_vec(),
            _ => f80_bytes(v).to_vec(),
        };
    }
    match name {
        "float" | "single" => (v as f32).to_le_bytes().to_vec(),
        "double" => v.to_le_bytes().to_vec(),
        "hfloat" => f16_bits(v).to_le_bytes().to_vec(),
        "bfloat16" => bf16_bits(v).to_le_bytes().to_vec(),
        _ => f80_bytes(v).to_vec(),
    }
}

/// IEEE binary16 encoding of an f64 value (round-to-nearest-even).
fn f16_bits(v: f64) -> u16 {
    // Inf/NaN: payload truncates from the f64 mantissa directly.
    let vb = v.to_bits();
    if (vb >> 52) & 0x7ff == 0x7ff {
        let sign = ((vb >> 48) & 0x8000) as u16;
        let mant = vb & ((1u64 << 52) - 1);
        return sign | 0x7c00 | ((mant >> 42) as u16);
    }
    let b = (v as f32).to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let frac = b & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x200 | ((frac >> 13) as u16) } else { 0 };
    }
    let e = exp - 112;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x800000;
        let shift = (14 - e) as u32;
        let mut h = (m >> shift) as u16;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && h & 1 == 1) {
            h += 1;
        }
        return sign | h;
    }
    let mut h = ((e as u16) << 10) | ((frac >> 13) as u16);
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h
}

/// bfloat16 encoding of an f64 value (round-to-nearest-even).
fn bf16_bits(v: f64) -> u16 {
    // Inf/NaN: payload truncates from the f64 mantissa directly.
    let vb = v.to_bits();
    if (vb >> 52) & 0x7ff == 0x7ff {
        let sign = ((vb >> 48) & 0x8000) as u16;
        let mant = vb & ((1u64 << 52) - 1);
        return sign | 0x7f80 | ((mant >> 45) as u16);
    }
    let b = (v as f32).to_bits();
    let lsb = (b >> 16) & 1;
    let rounded = b.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn directive_name(word: &str) -> &str {
    word.trim_start_matches('.')
}

/// The optional `, fill[, max]` tail of an alignment directive. An
/// empty fill slot (`.p2align 4,,10`) means the default fill.
fn align_fill_max(t: &mut GToks, lineno: usize, numlabels: &NumLabels) -> Result<(Option<Expr>, Option<Expr>), String> {
    if !t.eat_punct(",") {
        return Ok((None, None));
    }
    let fill = if matches!(t.peek(), Some(GTok::Punct(","))) {
        None
    } else {
        Some(t.expr(lineno, numlabels)?)
    };
    let max = if t.eat_punct(",") { Some(t.expr(lineno, numlabels)?) } else { None };
    Ok((fill, max))
}

pub(crate) fn parse_directive(g: &[GTok], line_no: u32, lineno: usize, numlabels: &NumLabels, arch: Arch, intel: bool, bits: u8) -> Result<Stmt, String> {
    let GTok::Ident(word) = &g[0] else {
        return Err("expected directive".into());
    };
    let name = directive_name(word);
    let mut t = GToks { g, pos: 1 };
    match name {
        "text" => Ok(section_stmt(".text", SectionKind::Text, None)),
        "data" => Ok(section_stmt(".data", SectionKind::Data, None)),
        "bss" => Ok(section_stmt(".bss", SectionKind::Bss, None)),
        "rodata" => Ok(section_stmt(".rodata", SectionKind::Rodata, None)),
        "intel_syntax" | "att_syntax" => {
            // Optional `noprefix` argument: registers lose their `%`.
            let noprefix = matches!(t.bump(), Some(GTok::Ident(w)) if w == "noprefix");
            Ok(Stmt::IntelSyntax(name == "intel_syntax", noprefix, line_no))
        }
        "bundle_lock" => {
            let on = !matches!(t.bump(), Some(GTok::Ident(w)) if w == "off");
            Ok(Stmt::BundleLock(on, line_no))
        }
        "bundle_unlock" => Ok(Stmt::BundleLock(false, line_no)),
        "bundle_align_mode" => {
            let exp = match t.bump() {
                Some(GTok::Int(v)) => *v,
                _ => return Err("expected exponent for .bundle_align_mode".into()),
            };
            Ok(Stmt::BundleAlign(exp, line_no))
        }
        "arch" => {
            let arg = match t.bump() {
                Some(GTok::Ident(n)) => n.clone(),
                Some(GTok::Str(b)) => String::from_utf8_lossy(b).into_owned(),
                Some(GTok::Int(v)) => v.to_string(),
                _ => String::new(),
            };
            Ok(Stmt::Arch(arg, line_no))
        }
        // RISC-V `.option push/pop/norvc/rvc`: only norvc affects
        // encoding (other toggles such as norelax keep glasm's
        // unconditional relaxation).
        "option" => {
            let kind = match t.bump() {
                Some(GTok::Ident(w)) if w == "push" => Some(0),
                Some(GTok::Ident(w)) if w == "pop" => Some(1),
                Some(GTok::Ident(w)) if w == "norvc" => Some(2),
                Some(GTok::Ident(w)) if w == "rvc" => Some(3),
                Some(GTok::Ident(w)) if w == "pic" => Some(4),
                Some(GTok::Ident(w)) if w == "nopic" => Some(5),
                _ => None,
            };
            Ok(match kind {
                Some(k) => Stmt::OptionCtl(k, line_no),
                None => Stmt::Ignored(line_no),
            })
        }
        "size" => {
            let name = match t.bump() {
                Some(GTok::Ident(n)) => n.clone(),
                _ => return Err("expected symbol name after .size".into()),
            };
            if !t.eat_punct(",") {
                return Err("expected `,' in .size".into());
            }
            let value = t.expr(lineno, numlabels)?;
            Ok(Stmt::Size {
                name,
                value,
                line: line_no,
            })
        }
        "struct" => {
            if t.pos < t.g.len() {
                return Err("`.struct' with arguments is not supported".into());
            }
            Ok(Stmt::StructStart(line_no))
        }
        "endstruct" => Ok(Stmt::EndStruct(line_no)),
        // RISC-V `.attribute tag, value` (consumed by the assembler's
        // `.riscv.attributes` emission).
        "attribute" => {
            let tag = match t.bump() {
                Some(GTok::Int(v)) if *v >= 0 => *v as u32,
                Some(GTok::Ident(w)) => match w.as_str() {
                    "stack_align" => 4,
                    "arch" => 5,
                    "unaligned_access" => 6,
                    "priv_spec" => 8,
                    "priv_spec_minor" => 10,
                    other => return Err(format!("unknown attribute tag `{other}'")),
                },
                _ => return Err("expected attribute tag".into()),
            };
            if !t.eat_punct(",") {
                return Err("expected `,' in .attribute".into());
            }
            let neg = t.eat_punct("-");
            let value = match t.bump() {
                Some(GTok::Str(bytes)) if !neg => crate::insn::AttrVal::Str(String::from_utf8_lossy(bytes).into_owned()),
                Some(GTok::Int(v)) => crate::insn::AttrVal::Int(if neg { -v } else { *v }),
                _ => return Err("expected attribute value".into()),
            };
            Ok(Stmt::RiscvAttribute { tag, value, line: line_no })
        }
        // Instruction width selectors; only 64-bit encodings exist here.
        "code16" => Ok(Stmt::Bits(16, line_no)),
        "code16gcc" => Ok(Stmt::BitsGcc16(16, line_no)),
        "code32" => Ok(Stmt::Bits(32, line_no)),
        "code64" => Ok(Stmt::Bits(64, line_no)),
        // GAS fails the assembly when a reached `.error` reports it.
        "error" => {
            let items = t.strings()?;
            let msg = items
                .iter()
                .map(|item| match item {
                    DataItem::Str(b) => String::from_utf8_lossy(b).into_owned(),
                    DataItem::Expr(_) => String::new(),
                })
                .collect::<String>();
            Err(if msg.is_empty() { format!(".error at line {line_no}") } else { msg })
        }
        // .section and .pushsection share the spec grammar; pushsection
        // additionally saves the section active before it for
        // .popsection/.previous (assemble.rs keeps the stack).
        "section" => Ok(Stmt::Section(parse_section(&mut t)?)),
        "pushsection" => Ok(Stmt::PushSection(parse_section(&mut t)?)),
        "unreq" => {
            // Drop a register alias: modelled as a constant-zero set,
            // which clears the alias table entry in `parse_module`.
            let name = match t.bump().cloned() {
                Some(GTok::Ident(n)) => n,
                _ => return Err("expected symbol name after .unreq".into()),
            };
            Ok(Stmt::Set {
                name,
                value: Expr::Int(0),
                line: line_no,
            })
        }
        "subsection" => {
            let n = match t.expr(lineno, numlabels)? {
                Expr::Int(v) if v >= 0 => v as u32,
                _ => return Err("`.subsection' needs a non-negative integer".into()),
            };
            Ok(Stmt::Subsection(n, line_no))
        }
        "previous" => Ok(Stmt::Previous(line_no)),
        "popsection" => Ok(Stmt::PopSection(line_no)),
        "set" | "equ" | "equiv" | "eqv" => {
            // The name may be quoted (` .equ "scale(1)", 1`).
            let name = match t.bump().cloned() {
                Some(GTok::Ident(n)) => n,
                Some(GTok::Str(b)) => String::from_utf8_lossy(&b).into_owned(),
                _ => return Err("expected symbol name after .set".into()),
            };
            if !t.eat_punct(",") {
                return Err("expected `,' after .set symbol".into());
            }
            // Bare `st(N)` is the x87 register (`.equ a, st(7)`).
            let value = if matches!(t.g.get(t.pos), Some(GTok::Ident(s)) if s == "st")
                && matches!(t.g.get(t.pos + 1), Some(GTok::Punct("(")))
                && matches!(t.g.get(t.pos + 2), Some(GTok::Int(_)))
                && matches!(t.g.get(t.pos + 3), Some(GTok::Punct(")")))
            {
                let GTok::Int(n) = t.g[t.pos + 2] else { unreachable!() };
                Expr::Sym(format!("st{n}"))
            } else {
                t.expr(lineno, numlabels)?
            };
            Ok(Stmt::Set { name, value, line: line_no })
        }
        "hidden" | "internal" | "protected" => {
            // ELF STV_* visibility values.
            let vis = match name {
                "internal" => 1,
                "hidden" => 2,
                _ => 3,
            };
            let mut names = Vec::new();
            while let Some(GTok::Ident(n)) = t.bump() {
                names.push(n.clone());
                if t.eat_punct(",") {
                    continue;
                }
                break;
            }
            Ok(Stmt::Visibility { names, vis, line: line_no })
        }
        "uleb128" | "sleb128" => {
            let mut items = Vec::new();
            loop {
                items.push(t.expr(lineno, numlabels)?);
                if !t.eat_punct(",") {
                    break;
                }
            }
            Ok(Stmt::Lleb {
                signed: name == "sleb128",
                items,
                line: line_no,
            })
        }
        "nops" => {
            let count = t.expr(lineno, numlabels)?;
            let max = if t.eat_punct(",") { Some(t.expr(lineno, numlabels)?) } else { None };
            Ok(Stmt::Nops { count, max, line: line_no })
        }
        "insn" if arch == Arch::X86_64 => parse_insn(&mut t, line_no, lineno, numlabels, intel, bits),
        "nop" if arch == Arch::X86_64 => Ok(Stmt::Data {
            size: 1,
            items: vec![DataItem::Expr(Expr::Int(0x90))],
            line: line_no,
        }),
        "globl" | "global" | "weak" | "extern" | "local" => {
            let mut names = Vec::new();
            while let Some(GTok::Ident(n)) = t.bump() {
                names.push(n.clone());
                if t.eat_punct(",") {
                    continue;
                }
                break;
            }
            if name == "weak" {
                Ok(Stmt::Weak(names, line_no))
            } else if name == "local" {
                Ok(Stmt::Local(names, line_no))
            } else if name == "extern" {
                Ok(Stmt::Extern(names, line_no))
            } else {
                Ok(Stmt::Global(names, line_no))
            }
        }
        "comm" | "lcomm" => {
            let global = name == "comm";
            let sym = t
                .bump()
                .and_then(|x| match x {
                    GTok::Ident(n) => Some(n.clone()),
                    _ => None,
                })
                .ok_or("expected symbol for .comm")?;
            if !t.eat_punct(",") {
                return Err("expected `,' after .comm symbol".into());
            }
            let size = t.expr(lineno, numlabels)?;
            let align = if t.eat_punct(",") {
                match t.bump() {
                    Some(GTok::Int(v)) => Some((*v).max(1) as u64),
                    _ => return Err("expected alignment for .comm".into()),
                }
            } else {
                None
            };
            Ok(Stmt::Comm {
                name: sym,
                size,
                align,
                global,
                line: line_no,
            })
        }
        "align" => {
            // On x86 ELF, .align is in bytes. The argument is a full
            // expression (`.align (1 << 6)` shapes in kernel headers).
            // On AArch64 and RISC-V, .align takes a log2 exponent.
            let v = t.expr(lineno, numlabels)?;
            let v = if arch == Arch::Aarch64 || matches!(arch, Arch::Riscv32 | Arch::Riscv64 | Arch::Riscv64Soft) {
                match v {
                    Expr::Int(k) => Expr::Int(1i64 << k.clamp(0, 40)),
                    _ => return Err(".align here needs a constant exponent".into()),
                }
            } else {
                v
            };
            let (fill, max) = align_fill_max(&mut t, lineno, numlabels)?;
            Ok(Stmt::Align {
                value: v,
                fill,
                max,
                line: line_no,
            })
        }
        "org" => {
            let v = t.expr(lineno, numlabels)?;
            if t.eat_punct(",") {
                // `.org expr, fill`: a nonzero fill byte is a shape no
                // current user emits; refuse rather than misfill.
                let fill = t.expr(lineno, numlabels)?;
                match fill {
                    Expr::Int(0) => {}
                    _ => return Err("`.org' nonzero fill value is not supported".into()),
                }
            }
            Ok(Stmt::Org(v, line_no))
        }
        "p2align" | "balign" => {
            let v = t.expr(lineno, numlabels)?;
            let bytes = if name == "p2align" {
                // Exponent form: evaluate then shift (values are small
                // alignment powers in practice).
                match v {
                    Expr::Int(k) => Expr::Int(1i64 << k.clamp(0, 40)),
                    _ => return Err("p2align needs a constant exponent".into()),
                }
            } else {
                v
            };
            let (fill, max) = align_fill_max(&mut t, lineno, numlabels)?;
            Ok(Stmt::Align {
                value: bytes,
                fill,
                max,
                line: line_no,
            })
        }
        "ascii" => {
            let items = t.strings()?;
            Ok(Stmt::Data { size: 1, items, line: line_no })
        }
        "string" | "asciz" => {
            let mut items = t.strings()?;
            if let Some(DataItem::Str(bytes)) = items.last_mut() {
                bytes.push(0);
            }
            Ok(Stmt::Data { size: 1, items, line: line_no })
        }
        "incbin" => {
            // `.incbin "file"[, skip[, count]]`: the file's bytes as data.
            let items = t.strings()?;
            let Some(DataItem::Str(path)) = items.first() else {
                return Err("expected a quoted file name for .incbin".into());
            };
            let path = String::from_utf8_lossy(path).into_owned();
            let skip = if t.eat_punct(",") { t.expr(lineno, numlabels)? } else { Expr::Int(0) };
            let count = if t.eat_punct(",") { t.expr(lineno, numlabels)? } else { Expr::Int(i64::MAX) };
            Ok(Stmt::IncBin { path, skip, count, line: line_no })
        }
        "octa" => {
            // 128-bit data: wider literals than the expression world
            // holds, so the items carry their own bytes.
            let mut items = Vec::new();
            loop {
                match t.bump().cloned() {
                    Some(GTok::Int(v)) => items.push(DataItem::Str((v as u128).to_le_bytes().to_vec())),
                    Some(GTok::BigInt(v)) => items.push(DataItem::Str(v.to_le_bytes().to_vec())),
                    Some(GTok::Str(bytes)) => items.push(DataItem::Str(bytes)),
                    other => return Err(format!("expected a literal number for .octa, got {other:?}")),
                }
                if !t.eat_punct(",") {
                    break;
                }
            }
            Ok(Stmt::Data { size: 16, items, line: line_no })
        }
        // `.slong`: 4-byte data whose relocations are R_X86_64_32S.
        "slong" => {
            let mut items = Vec::new();
            loop {
                let e = t.expr(lineno, numlabels)?;
                items.push(DataItem::Expr(Expr::Mod {
                    kind: crate::expr::ModKind::SLong32S,
                    inner: Box::new(e),
                }));
                if !t.eat_punct(",") {
                    break;
                }
            }
            Ok(Stmt::Data { size: 4, items, line: line_no })
        }
        // `.dc.a`: pointer-sized data (8 bytes except RISC-V 32).
        "dc.a" => {
            let size = if arch == Arch::Riscv32 { 4 } else { 8 };
            let mut items = Vec::new();
            loop {
                items.push(DataItem::Expr(t.expr(lineno, numlabels)?));
                if !t.eat_punct(",") {
                    break;
                }
            }
            Ok(Stmt::Data { size, items, line: line_no })
        }
        // `.weakref alias, target`: the alias names the target.
        "weakref" => {
            let alias = match t.bump().cloned() {
                Some(GTok::Ident(n)) => n,
                _ => return Err("expected symbol name after .weakref".into()),
            };
            if !t.eat_punct(",") {
                return Err("expected `,' after .weakref symbol".into());
            }
            let target = match t.bump().cloned() {
                Some(GTok::Ident(n)) => n,
                _ => return Err("expected target symbol after .weakref".into()),
            };
            Ok(Stmt::Set {
                name: alias,
                value: Expr::Sym(target),
                line: line_no,
            })
        }
        // Floating-point data: `.float`/`.single` (binary32),
        // `.double` (binary64), `.tfloat`/`.dc.x` (80-bit x87),
        // `.hfloat` (binary16), `.bfloat16` (bfloat16). Values are
        // decimal float literals, integers, `Inf`, or `0x:` hex bit
        // patterns (left-aligned to the directive width).
        "tfloat" | "double" | "float" | "single" | "hfloat" | "bfloat16" | "float16" | "dc.x" => {
            // `.float16` is the AArch64 spelling of `.hfloat`.
            let name = if name == "float16" { "hfloat" } else { name };
            let width: u32 = match name {
                "float" | "single" => 32,
                "double" => 64,
                "hfloat" | "bfloat16" => 16,
                _ => 80,
            };
            let mut items = Vec::new();
            loop {
                items.push(DataItem::Str(float_value_bytes(&mut t, name, width)?));
                if !t.eat_punct(",") {
                    break;
                }
            }
            Ok(Stmt::Data { size: 1, items, line: line_no })
        }
        // `.dcb.x count, value`: the x87 value repeated count times.
        "dcb.x" => {
            let count = const_int(&t.expr(lineno, numlabels)?).ok_or("expected count for .dcb.x")?;
            if !t.eat_punct(",") {
                return Err("expected `,' after .dcb.x count".into());
            }
            let one = float_value_bytes(&mut t, "tfloat", 80)?;
            let mut bytes = Vec::new();
            for _ in 0..count.max(0) {
                bytes.extend_from_slice(&one);
            }
            Ok(Stmt::Data {
                size: 1,
                items: vec![DataItem::Str(bytes)],
                line: line_no,
            })
        }
        // `.ds.x count, fill`: count 10-byte blocks of the fill byte.
        "ds.x" => {
            let count = const_int(&t.expr(lineno, numlabels)?).ok_or("expected count for .ds.x")?;
            if !t.eat_punct(",") {
                return Err("expected `,' after .ds.x count".into());
            }
            let fill = const_int(&t.expr(lineno, numlabels)?).ok_or("expected fill value for .ds.x")?;
            Ok(Stmt::Data {
                size: 1,
                items: vec![DataItem::Str(vec![fill as u8; (count.max(0) as usize) * 10])],
                line: line_no,
            })
        }
        d if data_directives(arch).iter().any(|(n, _)| *n == d) => {
            let size = data_directives(arch).iter().find(|(n, _)| *n == d).unwrap().1;
            let mut items = Vec::new();
            loop {
                items.push(DataItem::Expr(t.expr(lineno, numlabels)?));
                if !t.eat_punct(",") {
                    break;
                }
            }
            if d == "inst" && arch == Arch::Aarch64 {
                return Ok(Stmt::Inst4 { items, line: line_no });
            }
            Ok(Stmt::Data { size, items, line: line_no })
        }
        "fill" => {
            // `.fill repeat[, size[, value]]`: repeats of a data item.
            let count = t.expr(lineno, numlabels)?;
            let size = if t.eat_punct(",") {
                match t.bump() {
                    Some(GTok::Int(v)) if *v == 1 || *v == 2 || *v == 4 || *v == 8 => *v as u8,
                    _ => return Err("expected 1/2/4/8 size for .fill".into()),
                }
            } else {
                1
            };
            let value = if t.eat_punct(",") { t.expr(lineno, numlabels)? } else { Expr::Int(0) };
            Ok(Stmt::Times {
                count,
                inner: Box::new(Stmt::Data {
                    size,
                    items: vec![DataItem::Expr(value)],
                    line: line_no,
                }),
                line: line_no,
            })
        }
        "zero" | "skip" | "space" => {
            // The count is a full expression (`.skip -(a - b) * n, 0x90`
            // padding guards in kernel asm); a non-positive count skips
            // nothing (assemble clamps it).
            let count = t.expr(lineno, numlabels)?;
            let fill = if t.eat_punct(",") {
                match t.bump() {
                    Some(GTok::Int(v)) => *v,
                    _ => return Err("expected fill value".into()),
                }
            } else {
                0
            };
            Ok(Stmt::Times {
                count,
                inner: Box::new(Stmt::Data {
                    size: 1,
                    items: vec![DataItem::Expr(Expr::Int(fill))],
                    line: line_no,
                }),
                line: line_no,
            })
        }
        d if IGNORED_DIRECTIVES.contains(&d) => Ok(Stmt::Ignored(line_no)),
        d if d.starts_with("cfi_") => Ok(Stmt::Ignored(line_no)),
        d if d.starts_with("stab") => Ok(Stmt::Ignored(line_no)),
        _ => Err(format!("unsupported assembler directive `.{name}'")),
    }
}

#[derive(Clone, Copy)]
enum SectionKind {
    Text,
    Data,
    Bss,
    Rodata,
}

fn section_stmt(name: &str, kind: SectionKind, align: Option<u64>) -> Stmt {
    let flags = match kind {
        SectionKind::Text => crate::insn::SectionFlags::Text,
        SectionKind::Data => crate::insn::SectionFlags::Data,
        SectionKind::Bss => crate::insn::SectionFlags::Bss,
        SectionKind::Rodata => crate::insn::SectionFlags::Rodata,
    };
    Stmt::Section(crate::insn::SectionSpec {
        name: name.to_string(),
        flags,
        align,
    })
}

fn parse_section(t: &mut GToks) -> Result<crate::insn::SectionSpec, String> {
    // The name is usually a bare ident, but the kernel's EXPORT_SYMBOL
    // expansion quotes it (`.section ".export_symbol","a"`); a quoted
    // name is the literal string, no escapes in practice.
    let name = match t.bump().cloned() {
        Some(GTok::Ident(name)) => name,
        Some(GTok::Str(bytes)) => String::from_utf8_lossy(&bytes).into_owned(),
        _ => return Err("expected section name".into()),
    };
    // Attributes: `.section name, "flags", @type`.
    let mut write = false;
    let mut exec = false;
    let mut nobits = false;
    let mut tls = name.starts_with(".tbss") || name.starts_with(".tdata");
    if t.eat_punct(",") {
        if let Some(GTok::Str(flags)) = t.bump() {
            for c in flags {
                match c {
                    b'w' | b'a' => write = true,
                    b'x' => exec = true,
                    b'T' => tls = true,
                    b'M' | b'S' | b'G' => {}
                    _ => {}
                }
            }
        }
        if t.eat_punct(",")
            && let Some(GTok::Ident(ty)) = t.bump()
            && (ty.contains("nobits") || ty.contains("NOBITS"))
        {
            nobits = true;
        }
    }
    let base = name.split('.').nth(1).unwrap_or("");
    if name.starts_with(".bss") {
        nobits = true;
        write = true;
    } else if name.starts_with(".text") {
        exec = true;
    } else if name.starts_with(".rodata") {
        // read-only data
    } else if name.starts_with(".data") || base.is_empty() {
        write = true;
    }
    let align = None;
    let flags = if tls {
        if nobits || name.starts_with(".tbss") {
            crate::insn::SectionFlags::TlsBss
        } else {
            crate::insn::SectionFlags::TlsData
        }
    } else {
        crate::insn::SectionFlags::Custom { write, exec, nobits, align }
    };
    Ok(crate::insn::SectionSpec {
        name: name.clone(),
        flags,
        align: None,
    })
}

// ---------------------------------------------------------------------
// `.insn` raw encoding
// ---------------------------------------------------------------------

#[derive(Clone, Debug)]
enum RawOp {
    Reg(i32),
    Mem {
        base: Option<i32>,
        index: Option<i32>,
        scale: u8,
        seg: i32,
        disp: Expr,
        rel: bool,
        force_sib: bool,
        /// Explicit size-word byte size (Intel syntax), 0 if none.
        size: u8,
    },
    Imm(Expr),
}

#[derive(Clone, Copy, Default)]
struct RawDeco {
    mask: i32,
    zero: bool,
    bcast: bool,
    bcast_n: u32,
    round: i8,
    sae: bool,
    disp_shift: Option<u32>,
    imm_size: Option<u8>,
}

#[derive(Clone, Copy, PartialEq)]
enum WKind {
    Fixed(bool),
    Ww,
}

#[derive(Clone, Copy)]
struct VexSpec {
    evex: bool,
    xop: bool,
    ll: u8,
    ll_set: bool,
    pp: u8,
    map: u8,
    w: WKind,
    nd: bool,
}

fn seg_prefix_byte(seg: i32) -> u8 {
    match crate::insns_gen::REGS[seg as usize].val {
        0 => 0x26,
        1 => 0x2e,
        2 => 0x36,
        3 => 0x3e,
        4 => 0x64,
        _ => 0x65,
    }
}

fn reg_val(id: i32) -> i32 {
    crate::insns_gen::REGS[id as usize].val
}

fn is_gpr(id: i32) -> bool {
    regs::flags(id as usize) & op::REG_CLASS_GPR != 0
}

/// Parses trailing `{...}` decorators after an `.insn` operand,
/// including the EVEX-only `{:dN}` compressed-displacement hint.
fn insn_decorators(t: &mut GToks, deco: &mut RawDeco) -> Result<(), String> {
    loop {
        if matches!(t.g.get(t.pos), Some(GTok::Punct("{"))) && matches!(t.g.get(t.pos + 1), Some(GTok::Punct(":"))) {
            t.bump();
            t.bump();
            match t.bump().cloned() {
                Some(GTok::Ident(name)) => {
                    if let Some(rest) = name.strip_prefix('d') {
                        let n: u32 = rest.parse().map_err(|_| "expected displacement size in `{:dN}'")?;
                        deco.disp_shift = Some(match n {
                            1 => 0,
                            2 => 1,
                            4 => 2,
                            8 => 3,
                            16 => 4,
                            32 => 5,
                            64 => 6,
                            other => return Err(format!("invalid .insn displacement size {other}")),
                        });
                    } else {
                        // Signed ({:sN}) hints carry bit 7: they
                        // select R_X86_64_32S over plain 32.
                        deco.imm_size = Some(match name.as_str() {
                            "u8" => 1,
                            "s8" => 1 | 0x80,
                            "u16" => 2,
                            "s16" => 2 | 0x80,
                            "u32" => 4,
                            "s32" => 4 | 0x80,
                            "u64" => 8,
                            "s64" => 8 | 0x80,
                            other => return Err(format!("unknown .insn size hint `{{:{other}}}'")),
                        });
                    }
                }
                _ => return Err("expected displacement size in `{:dN}'".into()),
            }
            if !t.eat_punct("}") {
                return Err("expected `}' in .insn decorator".into());
            }
            continue;
        }
        if !matches!(t.g.get(t.pos), Some(GTok::Punct("{"))) {
            break;
        }
        let mut tmp = Operand::imm(Expr::Int(0));
        if let Some(shift) = super::x86::parse_evex_decorators(t, &mut tmp)? {
            deco.disp_shift = Some(shift);
        }
        if tmp.mask >= 0 {
            deco.mask = tmp.mask;
        }
        deco.zero |= tmp.zero;
        deco.bcast |= tmp.bcast;
        if tmp.bcast_n != 0 {
            deco.bcast_n = tmp.bcast_n;
        }
        if tmp.round >= 0 {
            deco.round = tmp.round;
        }
        deco.sae |= tmp.sae;
    }
    Ok(())
}

fn parse_insn_operand_att(t: &mut GToks, lineno: usize, numlabels: &NumLabels) -> Result<(RawOp, RawDeco), String> {
    let mut deco = RawDeco {
        mask: -1,
        round: -1,
        ..Default::default()
    };
    let mut seg: i32 = -1;
    if let (Some(GTok::Reg(name)), Some(GTok::Punct(":"))) = (t.g.get(t.pos), t.g.get(t.pos + 1))
        && ["es", "cs", "ss", "ds", "fs", "gs"].contains(&name.as_str())
    {
        seg = regs::lookup(name).expect("segment register name") as i32;
        t.bump();
        t.bump();
    }
    let indirect = matches!(t.g.get(t.pos), Some(GTok::Star));
    if indirect {
        t.bump();
    }
    let op = if matches!(t.g.get(t.pos), Some(GTok::Imm)) {
        t.bump();
        RawOp::Imm(t.expr(lineno, numlabels)?)
    } else if let Some(GTok::Reg(name)) = t.g.get(t.pos).cloned() {
        t.bump();
        if name == "eip" {
            return Err("`%eip' is not a valid .insn operand".into());
        }
        let r = regs::lookup(&name).ok_or_else(|| format!("unknown register `%{name}'"))?;
        RawOp::Reg(r as i32)
    } else {
        // Memory `disp(base,index,scale)` or a bare displacement.
        let had_paren_group = matches!(t.g.get(t.pos), Some(GTok::Punct("(")));
        let disp = t.expr_ex(lineno, numlabels, false)?;
        let mut base: Option<i32> = None;
        let mut index: Option<i32> = None;
        let mut scale: u8 = 1;
        let mut rel = false;
        let mut force_sib = false;
        if matches!(t.g.get(t.pos), Some(GTok::Punct("("))) {
            t.bump();
            if let Some(GTok::Reg(bname)) = t.g.get(t.pos).cloned() {
                t.bump();
                if bname == regs::RIP {
                    rel = true;
                } else if bname != "eip" {
                    let r = regs::lookup(&bname).ok_or_else(|| format!("unknown register `%{bname}'"))?;
                    base = Some(r as i32);
                }
            }
            if t.eat_punct(",") {
                if let Some(GTok::Reg(iname)) = t.g.get(t.pos).cloned() {
                    t.bump();
                    if iname == "riz" || iname == "eiz" {
                        force_sib = true;
                    } else {
                        let r = regs::lookup(&iname).ok_or_else(|| format!("unknown register `%{iname}'"))?;
                        index = Some(r as i32);
                    }
                }
                if t.eat_punct(",") {
                    match t.bump() {
                        Some(GTok::Int(k)) if matches!(*k, 1 | 2 | 4 | 8) => scale = *k as u8,
                        _ => return Err("expected scale".into()),
                    }
                }
            }
            if !t.eat_punct(")") {
                return Err("expected `)'".into());
            }
        }
        let _ = (had_paren_group, indirect);
        RawOp::Mem {
            base,
            index,
            scale,
            seg,
            disp,
            rel,
            force_sib,
            size: 0,
        }
    };
    insn_decorators(t, &mut deco)?;
    // A segment override only rides on memory; the caller recomputes
    // the prefix byte from Mem operands.
    if let RawOp::Mem { seg: s, .. } = &op {
        let _ = s;
    }
    Ok((op, deco))
}

fn op_to_raw(o: &Operand) -> (RawOp, RawDeco) {
    let deco = RawDeco {
        mask: o.mask,
        zero: o.zero,
        bcast: o.bcast,
        bcast_n: o.bcast_n,
        round: o.round,
        sae: o.sae,
        disp_shift: None,
        imm_size: None,
    };
    if let Some(e) = &o.imm {
        return (RawOp::Imm(e.clone()), deco);
    }
    if let Some(d) = &o.disp {
        let rel = o.eaflags & crate::insn::eaf::REL != 0;
        return (
            RawOp::Mem {
                base: if o.basereg >= 0 { Some(o.basereg) } else { None },
                index: if o.indexreg >= 0 { Some(o.indexreg) } else { None },
                scale: if o.scale == 0 { 1 } else { o.scale },
                seg: o.seg,
                disp: d.clone(),
                rel,
                force_sib: o.eaflags & crate::insn::eaf::SIB != 0,
                size: o.mem_size,
            },
            deco,
        );
    }
    (RawOp::Reg(o.basereg), deco)
}

fn parse_insn(t: &mut GToks, line_no: u32, lineno: usize, numlabels: &NumLabels, intel: bool, bits: u8) -> Result<Stmt, String> {
    let mut force_disp8 = false;
    let mut force_disp32 = false;
    let mut force_vex3 = false;
    let mut force_vex2 = false;
    let mut force_rex = false;
    let mut force_rex2 = false;
    let mut force_nf = false;
    while matches!(t.peek(), Some(GTok::Punct("{"))) {
        let name = match t.g.get(t.pos + 1) {
            Some(GTok::Ident(n)) => n.clone(),
            _ => break,
        };
        match name.as_str() {
            "disp8" => force_disp8 = true,
            "disp32" => force_disp32 = true,
            "vex3" => force_vex3 = true,
            "vex2" => force_vex2 = true,
            "rex" => force_rex = true,
            "rex2" => force_rex2 = true,
            "nf" => force_nf = true,
            "vex" | "evex" | "load" | "store" => {}
            _ => break,
        }
        t.bump();
        t.bump();
        if !t.eat_punct("}") {
            return Err("expected `}' after .insn decorator".into());
        }
    }
    // Legacy prefix words.
    let mut lock = false;
    let mut rep: Option<u8> = None;
    let mut data16 = false;
    let mut addr32 = false;
    let mut notrack = false;
    let mut seg_word: Option<u8> = None;
    let mut rex_bits: u32 = 0;
    while let Some(GTok::Ident(word)) = t.peek().cloned() {
        match word.as_str() {
            "lock" => lock = true,
            "rep" | "repe" | "repz" | "xrelease" => rep = Some(0xf3),
            "repne" | "repnz" | "bnd" | "xacquire" => rep = Some(0xf2),
            "data16" => data16 = true,
            "addr32" | "addr16" => addr32 = true,
            "notrack" => notrack = true,
            "cs" => seg_word = Some(0x2e),
            "ss" => seg_word = Some(0x36),
            "ds" => seg_word = Some(0x3e),
            "es" => seg_word = Some(0x26),
            "fs" => seg_word = Some(0x64),
            "gs" => seg_word = Some(0x65),
            w if super::is_rex_prefix(w) => {
                if w == "rex64" {
                    rex_bits |= 8;
                } else if let Some(suffix) = w.strip_prefix("rex.") {
                    for c in suffix.chars() {
                        rex_bits |= match c {
                            'w' => 8,
                            'r' => 4,
                            'x' => 2,
                            _ => 1,
                        };
                    }
                }
                force_rex = true;
            }
            _ => break,
        }
        t.bump();
    }
    // Opcode spec.
    let mut spec: Option<VexSpec> = None;
    let opcode_val: i64 = match t.bump().cloned() {
        Some(GTok::Ident(name)) if name.to_ascii_lowercase().starts_with("vex.") || name.to_ascii_lowercase().starts_with("evex.") => {
            let lower = name.to_ascii_lowercase();
            let evex = lower.starts_with("evex.");
            let mut s = VexSpec {
                evex,
                xop: false,
                ll: 0,
                ll_set: false,
                pp: 0,
                map: 1,
                w: WKind::Ww,
                nd: false,
            };
            for part in lower.split('.').skip(1) {
                match part {
                    "l0" | "128" | "lz" => {
                        s.ll = 0;
                        s.ll_set = true;
                    }
                    "l1" | "256" => {
                        s.ll = 1;
                        s.ll_set = true;
                    }
                    "l2" | "512" => {
                        s.ll = 2;
                        s.ll_set = true;
                    }
                    "lig" => s.ll = 0,
                    "np" => s.pp = 0,
                    "66" => s.pp = 1,
                    "f3" => s.pp = 2,
                    "f2" => s.pp = 3,
                    "0f" => s.map = 1,
                    "0f38" => s.map = 2,
                    "0f3a" => s.map = 3,
                    "w0" => s.w = WKind::Fixed(false),
                    "w1" => s.w = WKind::Fixed(true),
                    "wig" => s.w = WKind::Fixed(false),
                    "ww" => s.w = WKind::Ww,
                    "nd" => s.nd = true,
                    // ZU shares the ND bit (EVEX P2 bit 4).
                    "zu" => s.nd = true,
                    p => {
                        if let Some(m) = p.strip_prefix('m').and_then(|x| x.parse::<u8>().ok()) {
                            s.map = m;
                        } else {
                            return Err(format!("unknown .insn VEX/EVEX field `{part}'"));
                        }
                    }
                }
            }
            if !evex && s.map >= 8 {
                s.xop = true;
            }
            spec = Some(s);
            match t.bump() {
                Some(GTok::Int(v)) => *v,
                other => return Err(format!("expected opcode byte for .insn, got {other:?}")),
            }
        }
        Some(GTok::Int(v)) => v,
        other => return Err(format!("expected opcode for .insn, got {other:?}")),
    };
    let mut reg_digit: Option<u8> = None;
    let mut plus_r = false;
    if t.eat_punct("/") {
        match t.bump() {
            Some(GTok::Int(d)) if (0..=7).contains(d) => reg_digit = Some(*d as u8),
            _ => return Err("expected register digit after `/` in .insn opcode".into()),
        }
    } else if t.eat_punct("+") {
        match t.bump() {
            Some(GTok::Ident(n)) if n == "r" => plus_r = true,
            _ => return Err("expected `r' after `+' in .insn opcode".into()),
        }
    }
    let is_vex = spec.is_some_and(|s| !s.evex);
    let is_evex = spec.is_some_and(|s| s.evex);
    let mut opcode: Vec<u8> = if spec.is_some() {
        vec![(opcode_val & 0xff) as u8]
    } else {
        let v = opcode_val as u64;
        if v == 0 {
            vec![0]
        } else {
            let n = 8 - v.leading_zeros() / 8;
            v.to_be_bytes()[8 - n as usize..].to_vec()
        }
    };
    t.eat_punct(",");
    // Operands (written order).
    let mut ops: Vec<(RawOp, RawDeco)> = Vec::new();
    let mut pending_round: i8 = -1;
    let mut pending_sae = false;
    let mut pending_scc: Option<u8> = None;
    let mut pending_dfv: Option<u8> = None;
    while t.pos < t.g.len() {
        if matches!(t.peek(), Some(GTok::Punct("{"))) {
            // `{scc=..., dfv=...}` scalar-condition decorators.
            let is_scc_dfv = matches!(t.g.get(t.pos + 1), Some(GTok::Ident(n)) if n == "scc" || n == "dfv") && matches!(t.g.get(t.pos + 2), Some(GTok::Punct("=")));
            if is_scc_dfv {
                t.bump(); // `{`
                let mut first = true;
                loop {
                    if !first {
                        if t.eat_punct("}") {
                            break;
                        }
                        if !t.eat_punct(",") {
                            return Err("expected `,' or `}' in .insn scc/dfv decorator".into());
                        }
                    }
                    first = false;
                    match t.bump().cloned() {
                        Some(GTok::Ident(name)) if name == "scc" => {
                            if !t.eat_punct("=") {
                                return Err("expected `=' after `scc' in .insn decorator".into());
                            }
                            match t.bump() {
                                Some(GTok::Int(v)) => pending_scc = Some((*v & 0xf) as u8),
                                other => return Err(format!("expected SCC value in .insn decorator, got {other:?}")),
                            }
                        }
                        Some(GTok::Ident(name)) if name == "dfv" => {
                            if !t.eat_punct("=") {
                                return Err("expected `=' after `dfv' in .insn decorator".into());
                            }
                            let mut mask = 0u8;
                            loop {
                                match t.bump().cloned() {
                                    Some(GTok::Ident(flag)) => {
                                        mask |= match flag.as_str() {
                                            "of" => 8,
                                            "sf" => 4,
                                            "zf" => 2,
                                            "cf" => 1,
                                            _ => return Err(format!("unknown DFV flag `{flag}'")),
                                        };
                                    }
                                    other => return Err(format!("expected DFV flag in .insn decorator, got {other:?}")),
                                }
                                // Stop before the separator when the
                                // next item is another assignment.
                                if matches!(t.g.get(t.pos), Some(GTok::Punct(","))) {
                                    let next_is_assign = matches!(t.g.get(t.pos + 1), Some(GTok::Ident(_))) && matches!(t.g.get(t.pos + 2), Some(GTok::Punct("=")));
                                    if next_is_assign {
                                        break;
                                    }
                                    t.bump();
                                    continue;
                                }
                                break;
                            }
                            pending_dfv = Some(mask);
                        }
                        other => return Err(format!("unexpected token in .insn scc/dfv decorator: {other:?}")),
                    }
                }
                t.eat_punct(",");
                continue;
            }
            let mut tmp = Operand::imm(Expr::Int(0));
            let _ = super::x86::parse_evex_decorators(t, &mut tmp)?;
            if tmp.round >= 0 || tmp.sae {
                pending_round = tmp.round;
                pending_sae = tmp.sae;
            }
            t.eat_punct(",");
            continue;
        }
        let (op, deco) = if intel {
            let o = super::x86::parse_intel_operand(t, lineno, numlabels, &super::RegAliases::new(), &super::EquDefs::new(), false, None, &mut false)?;
            let mut deco = RawDeco {
                mask: -1,
                round: -1,
                ..Default::default()
            };
            insn_decorators(t, &mut deco)?;
            let (raw, _) = op_to_raw(&o);
            (raw, deco)
        } else {
            parse_insn_operand_att(t, lineno, numlabels)?
        };
        ops.push((op, deco));
        if !t.eat_punct(",") {
            break;
        }
    }
    if t.pos < t.g.len() {
        return Err(format!("unexpected token in .insn: {:?}", t.g[t.pos]));
    }
    // Intel-syntax operands are written dest-first; the role
    // assignment below works in AT&T written order.
    if intel {
        ops.reverse();
    }
    // Roles: immediates written first encode last (possibly several).
    // VEX/EVEX spec forms assign roles from the tail instead (the
    // front operands become immediates there, handled below).
    let mut imm: Vec<(Expr, Option<u8>)> = Vec::new();
    if !(spec.is_some() && reg_digit.is_none() && !plus_r) {
        while matches!(ops.first(), Some((RawOp::Imm(_), _))) {
            let (RawOp::Imm(e), d) = ops.remove(0) else { unreachable!() };
            imm.push((e, d.imm_size));
        }
    }
    let mut dest: Option<(i32, RawDeco)> = None;
    let mut vvvv: Option<(i32, RawDeco)> = None;
    let mut rm: Option<(RawOp, RawDeco)> = None;
    let mut reg_field: u8 = reg_digit.unwrap_or(0);
    let mut plus_r_reg: Option<i32> = None;
    if plus_r {
        match ops.pop() {
            Some((RawOp::Reg(id), _)) => {
                plus_r_reg = Some(id);
                let last = opcode.len() - 1;
                opcode[last] = opcode[last] & !7 | (reg_val(id) as u8 & 7);
            }
            _ => return Err("`.insn ...+r' needs one register operand".into()),
        }
    } else if reg_digit.is_some() {
        if (is_vex || is_evex) && ops.len() >= 2 {
            vvvv = match ops.pop() {
                Some((RawOp::Reg(id), d)) => Some((id, d)),
                _ => return Err("expected vvvv register operand in .insn".into()),
            };
        }
        rm = ops.into_iter().next();
    } else if spec.is_none() && ops.len() == 2 && matches!(ops[0].0, RawOp::Reg(_)) && matches!(ops[1].0, RawOp::Mem { .. }) {
        // `[reg, mem]`: the register is the ModRM reg field (cdr forms).
        dest = match ops.remove(0) {
            (RawOp::Reg(id), d) => Some((id, d)),
            _ => unreachable!(),
        };
        rm = ops.pop();
    } else if spec.is_some() {
        // VEX/EVEX roles classify operands by type: immediates
        // are collected wherever written; a trailing memory
        // operand makes it a store (reg-field before it, vvvv
        // before that); otherwise the last register is the
        // destination, the memory operand (or leftmost register)
        // is r/m, and the rightmost remaining register is vvvv.
        // Registers left over at the front pack into imm8s.
        let mut front_imm: Vec<(Expr, Option<u8>)> = Vec::new();
        let mut rest: Vec<(RawOp, RawDeco)> = Vec::new();
        for (o, d) in ops.drain(..) {
            match o {
                RawOp::Imm(e) => front_imm.push((e, d.imm_size)),
                other => rest.push((other, d)),
            }
        }
        if matches!(rest.last(), Some((RawOp::Mem { .. }, _))) {
            rm = rest.pop();
            dest = match rest.pop() {
                Some((RawOp::Reg(id), d)) => Some((id, d)),
                Some(_) => return Err("expected register operand in .insn".into()),
                None => None,
            };
            vvvv = match rest.pop() {
                Some((RawOp::Reg(id), d)) => Some((id, d)),
                Some(_) => return Err("expected vvvv register operand in .insn".into()),
                None => None,
            };
        } else {
            dest = match rest.pop() {
                Some((RawOp::Reg(id), d)) => Some((id, d)),
                None => None,
                Some(_) => return Err("expected register destination operand in .insn".into()),
            };
            if let Some(p) = rest.iter().position(|(o, _)| matches!(o, RawOp::Mem { .. })) {
                rm = Some(rest.remove(p));
            } else if matches!(rest.first(), Some((RawOp::Reg(_), _))) {
                rm = Some(rest.remove(0));
            }
            if let Some(p) = rest.iter().rposition(|(o, _)| matches!(o, RawOp::Reg(_)))
                && let (RawOp::Reg(id), d) = rest.remove(p)
            {
                vvvv = Some((id, d));
            }
        }
        if rest.iter().any(|(o, _)| matches!(o, RawOp::Mem { .. })) {
            return Err("unexpected memory operand in .insn".into());
        }
        // A lone leftover register packs above a lone constant
        // (`$2, %xmm8` -> 0x82); otherwise each leftover register
        // is its own packed imm8 entry.
        let front_regs: Vec<i32> = rest
            .iter()
            .filter_map(|(o, _)| match o {
                RawOp::Reg(id) => Some(*id),
                _ => None,
            })
            .collect();
        if front_regs.len() == 1
            && front_imm.len() == 1
            && let Expr::Int(v) = front_imm[0].0
        {
            let packed = (((reg_val(front_regs[0]) & 0xF) as i64) << 4) | (v & 0xF);
            imm.push((Expr::Int(packed), front_imm[0].1.or(Some(1))));
        } else {
            imm.extend(front_imm);
            for id in front_regs {
                imm.push((Expr::Int(((reg_val(id) & 0xF) << 4) as i64), Some(1)));
            }
        }
    } else {
        match ops.pop() {
            Some((RawOp::Reg(id), d)) => dest = Some((id, d)),
            Some((RawOp::Mem { .. }, _)) => return Err("expected register operand in .insn".into()),
            Some((RawOp::Imm(_), _)) => return Err("unexpected immediate in .insn operands".into()),
            None => {}
        }
        if spec.is_some() && !ops.is_empty() {
            // The operand before the destination is vvvv when a memory
            // (or second register) operand remains beneath it.
            if ops.len() >= 2 {
                vvvv = match ops.pop() {
                    Some((RawOp::Reg(id), d)) => Some((id, d)),
                    _ => return Err("expected vvvv register operand in .insn".into()),
                };
            }
        }
        rm = ops.pop();
        if let Some((id, _)) = dest {
            reg_field = (reg_val(id) & 7) as u8;
        }
    }
    if let Some((id, _)) = dest {
        reg_field = (reg_val(id) & 7) as u8;
    }
    if matches!(rm, Some((RawOp::Imm(_), _)))
        && let Some((RawOp::Imm(e), d)) = rm.take()
    {
        imm.push((e, d.imm_size));
    }
    // Segment override byte (from the memory operand, if any).
    let mut seg_byte: Option<u8> = None;
    if let Some((RawOp::Mem { seg, .. }, _)) = &rm
        && *seg >= 0
    {
        seg_byte = Some(seg_prefix_byte(*seg));
    }
    // Address-size scan: a 32-bit-only base/index register implies 67.
    let mut any32_addr = false;
    if let Some((RawOp::Mem { base, index, .. }, _)) = &rm {
        for r in [*base, *index].into_iter().flatten() {
            let f = regs::flags(r as usize);
            if f & op::BITS32 != 0 && f & op::BITS64 == 0 {
                any32_addr = true;
            }
        }
    }
    let mut prefix: Vec<u8> = Vec::new();
    if let Some(b) = seg_byte {
        prefix.push(b);
    } else if let Some(b) = seg_word {
        prefix.push(b);
    } else if notrack {
        prefix.push(0x3e);
    }
    if addr32 || (any32_addr && bits != 32) {
        prefix.push(0x67);
    }
    // Leading legacy-prefix bytes of a raw opcode spec are emitted
    // with the other prefixes (after segment/addr-size, before
    // operand-size/lock/rep and any generated REX), as in GAS.
    if spec.is_none() {
        while opcode.len() > 1 && matches!(opcode[0], 0xf0 | 0xf2 | 0xf3 | 0x2e | 0x36 | 0x3e | 0x26 | 0x64 | 0x65 | 0x66 | 0x67) {
            prefix.push(opcode.remove(0));
        }
    }
    // Generated operand-size prefix: a relevant (dest / +r /
    // rm-register) operand whose width differs from the mode
    // default (16 in .code16[.gcc], else 32) takes a 66, unless a
    // relevant operand is 64-bit (REX.W instead).
    let rel_width = |id: i32| -> u8 {
        if !is_gpr(id) {
            return 0;
        }
        let f = regs::flags(id as usize);
        if f & op::BITS64 != 0 {
            64
        } else if f & op::BITS32 != 0 {
            32
        } else if f & op::BITS16 != 0 {
            16
        } else {
            0
        }
    };
    let mut rel16 = false;
    let mut rel32 = false;
    let mut rel64 = false;
    let scan_rel = |id: i32, a: &mut bool, b: &mut bool, c: &mut bool| match rel_width(id) {
        16 => *a = true,
        32 => *b = true,
        64 => *c = true,
        _ => {}
    };
    if let Some((id, _)) = dest {
        scan_rel(id, &mut rel16, &mut rel32, &mut rel64);
    }
    if let Some(id) = plus_r_reg {
        scan_rel(id, &mut rel16, &mut rel32, &mut rel64);
    }
    if let Some((RawOp::Reg(id), _)) = &rm {
        scan_rel(*id, &mut rel16, &mut rel32, &mut rel64);
    }
    let gen66 = !rel64 && ((rel16 && bits != 16) || (rel32 && bits == 16));
    if data16 || gen66 {
        prefix.push(0x66);
    }
    if lock {
        prefix.push(0xf0);
    }
    if let Some(r) = rep {
        prefix.push(r);
    }
    // Reg-field / index / base extension bits.
    let dest_val = dest.map(|(id, _)| reg_val(id)).unwrap_or(0);
    let vvvv_val = vvvv.map(|(id, _)| reg_val(id)).unwrap_or(0);
    let (base_val, index_val, rm_reg_val) = match &rm {
        Some((RawOp::Mem { base, index, .. }, _)) => (base.map_or(0, reg_val), index.map_or(0, reg_val), 0),
        Some((RawOp::Reg(id), _)) => (0, 0, reg_val(*id)),
        _ => (0, 0, 0),
    };
    let mut evex_disp_shift: Option<u32> = None;
    let ext_r = dest_val >= 8 || dest_val >= 16;
    let ext_x = index_val >= 8;
    let ext_b = base_val >= 8 || rm_reg_val >= 8 || plus_r_reg.is_some_and(|id| reg_val(id) >= 8);
    if let Some(s) = spec {
        let w = match s.w {
            WKind::Fixed(b) => b,
            // Ww follows the destination (or r/m register) width.
            WKind::Ww => {
                dest.is_some_and(|(id, _)| is_gpr(id) && regs::flags(id as usize) & op::BITS64 != 0)
                    || (dest.is_none() && matches!(&rm, Some((RawOp::Reg(id), _)) if is_gpr(*id) && regs::flags(*id as usize) & op::BITS64 != 0))
            }
        };
        // Without an explicit L field, the vector length follows the
        // largest vector register operand.
        let eff_ll = if s.ll_set {
            s.ll
        } else {
            let vlen = |id: i32| {
                let f = regs::flags(id as usize);
                if f & op::REG_CLASS_RM_ZMM != 0 {
                    2
                } else if f & op::REG_CLASS_RM_YMM != 0 {
                    1
                } else {
                    0
                }
            };
            let mut m = dest.map_or(0, |(id, _)| vlen(id));
            if let Some((id, _)) = vvvv {
                m = m.max(vlen(id));
            }
            if let Some((RawOp::Reg(id), _)) = &rm {
                m = m.max(vlen(*id));
            }
            m
        };
        if s.evex {
            let mut p0 = 0xf0 | (s.map & 7);
            if dest_val & 8 != 0 {
                p0 ^= 0x80;
            }
            if index_val & 8 != 0 {
                p0 ^= 0x40;
            }
            if base_val & 8 != 0 || rm_reg_val & 8 != 0 {
                p0 ^= 0x20;
            }
            if dest_val & 16 != 0 {
                p0 ^= 0x10;
            }
            if base_val & 16 != 0 || rm_reg_val & 16 != 0 {
                // A register r/m vector operand's bit 4 rides in
                // the X slot; a GPR base/r/m bit 4 rides in P0 bit 3.
                let rm_is_vec_reg = matches!(&rm, Some((RawOp::Reg(id), _)) if regs::flags(*id as usize) & op::REG_CLASS_VECTOR != 0);
                if rm_is_vec_reg && base_val & 16 == 0 {
                    p0 &= !0x40;
                } else {
                    p0 |= 0x08;
                }
            }
            let index_id = match &rm {
                Some((RawOp::Mem { index: Some(id), .. }, _)) => Some(*id),
                _ => None,
            };
            let vec_x = index_id.is_some_and(|id| regs::flags(id as usize) & op::REG_CLASS_VECTOR != 0);
            // With an SCC decorator the vvvv field carries the DFV
            // flag mask (stored un-inverted) instead of a register.
            let vvvv_field = if pending_scc.is_some() || pending_dfv.is_some() {
                pending_dfv.unwrap_or(0)
            } else {
                ((!(vvvv_val & 0xF)) & 0xF) as u8
            };
            let mut p1 = (if w { 0x80 } else { 0 }) | vvvv_field << 3 | 0x04 | s.pp;
            if index_val & 16 != 0 && !vec_x {
                p1 ^= 0x04;
            }
            let dest_deco = dest.map(|(_, d)| d);
            let rm_deco = rm.as_ref().map(|(_, d)| *d);
            let round = dest_deco.and_then(|d| (d.round >= 0).then_some(d.round)).unwrap_or(pending_round);
            let sae = pending_sae || dest_deco.is_some_and(|d| d.sae);
            let bcast = rm_deco.is_some_and(|d| d.bcast);
            // Compressed-displacement tuple: a memory size word
            // sizes it; else the full vector width (explicit L or
            // the widest vector register operand); {1toN} narrows
            // it. An unknown tuple forces disp32 (an explicit
            // {:dN} hint still wins at the end).
            let bcast_log2 = rm_deco.filter(|d| d.bcast_n != 0).map(|d| d.bcast_n.trailing_zeros());
            let narrow = |base: u32| match bcast_log2 {
                Some(l) => base.checked_sub(l),
                None => Some(base),
            };
            let mem_size = match &rm {
                Some((RawOp::Mem { size, .. }, _)) if *size > 0 => Some(*size as u32),
                _ => None,
            };
            let is_vec = |id: i32| regs::flags(id as usize) & op::REG_CLASS_VECTOR != 0;
            let vec_known = s.ll_set || dest.is_some_and(|(id, _)| is_vec(id)) || vvvv.is_some_and(|(id, _)| is_vec(id)) || matches!(&rm, Some((RawOp::Reg(id), _)) if is_vec(*id));
            evex_disp_shift = match mem_size {
                Some(sz) => Some(sz.trailing_zeros()),
                None if vec_known => narrow(4 + eff_ll as u32),
                None => None,
            };
            // Without an explicit L, a memory size word also
            // dictates the LL field (from size x broadcast count).
            let hint_ll = rm_deco
                .and_then(|d| d.disp_shift)
                .map(|sh| {
                    let nb = rm_deco.filter(|d| d.bcast_n != 0).map(|d| d.bcast_n.trailing_zeros()).unwrap_or(0);
                    (sh + nb).saturating_sub(4).min(2) as u8
                })
                .unwrap_or(0);
            let eff_ll = if s.ll_set {
                eff_ll
            } else if let Some(sz) = mem_size {
                let t = sz * rm_deco.filter(|d| d.bcast_n != 0).map(|d| d.bcast_n).unwrap_or(1);
                let m = if t >= 64 {
                    2
                } else if t >= 32 {
                    1
                } else {
                    0
                };
                m.max(hint_ll)
            } else {
                eff_ll.max(hint_ll)
            };
            if evex_disp_shift.is_none() && rm_deco.and_then(|d| d.disp_shift).is_none() && matches!(&rm, Some((RawOp::Mem { .. }, _))) {
                force_disp32 = true;
            }
            let mut ll = eff_ll;
            let b = bcast || round >= 0 || sae;
            if round >= 0 {
                ll = round as u8;
            }
            let mut p2 = (ll << 5) | ((((vvvv_val >> 4) & 1) ^ 1) as u8) << 3;
            if b {
                p2 |= 0x10;
            }
            if s.nd {
                p2 |= 0x10;
            }
            if index_val & 16 != 0 && vec_x {
                p2 ^= 0x08;
            }
            if force_nf {
                p2 |= 0x04;
            }
            if let Some(scc) = pending_scc {
                p2 = (p2 & 0xf0) | scc;
            }
            if let Some(d) = dest_deco {
                if d.mask >= 0 {
                    p2 |= (reg_val(d.mask) & 7) as u8;
                }
                if d.zero {
                    p2 |= 0x80;
                }
            }
            prefix.extend_from_slice(&[0x62, p0, p1, p2]);
        } else {
            let vvvv_inv = (((!vvvv_val) & 0xF) as u8) << 3;
            let lbit = (eff_ll & 1) << 2;
            let need3 = s.map != 1 || s.xop || ext_x || ext_b || w || force_vex3;
            if force_vex2 && !need3 {
                // 2-byte form below.
            }
            if need3 && !force_vex2 {
                let b0 = if s.xop { 0x8f } else { 0xc4 };
                let mut b1 = s.map & 31;
                if dest_val & 8 == 0 {
                    b1 |= 0x80;
                }
                if index_val & 8 == 0 {
                    b1 |= 0x40;
                }
                if base_val & 8 == 0 && rm_reg_val & 8 == 0 {
                    b1 |= 0x20;
                }
                let b2 = (if w { 0x80 } else { 0 }) | vvvv_inv | lbit | s.pp;
                prefix.extend_from_slice(&[b0, b1, b2]);
            } else {
                let mut b1 = vvvv_inv | lbit | s.pp;
                if dest_val & 8 == 0 {
                    b1 |= 0x80;
                }
                prefix.extend_from_slice(&[0xc5, b1]);
            }
        }
    } else {
        // REX.W follows the ModRM reg-field / +r / rm-register
        // operand width, not the base/index registers.
        let reg64 = |id: i32| is_gpr(id) && regs::flags(id as usize) & op::BITS64 != 0;
        let w64 = dest.is_some_and(|(id, _)| reg64(id)) || plus_r_reg.is_some_and(reg64) || matches!(&rm, Some((RawOp::Reg(id), _)) if reg64(*id));
        let w_bit = rex_bits & 8 != 0 || w64;
        let mut rex = 0u8;
        if w_bit {
            rex |= 8;
        }
        if ext_r {
            rex |= 4;
        }
        if ext_x {
            rex |= 2;
        }
        if ext_b {
            rex |= 1;
        }
        let plus_val = plus_r_reg.map_or(0, reg_val);
        // REX2 is emitted for an explicit {rex2} or whenever an
        // operand register needs the extended numbering.
        let use_rex2 = force_rex2 || dest_val >= 16 || index_val >= 16 || base_val >= 16 || rm_reg_val >= 16 || plus_val >= 16;
        if use_rex2 {
            // REX2: D5 + extension byte (R4/X4/B4 in bits 6/5/4,
            // W/R/X/B in bits 3..0); GAS also sets bit 7 when the
            // opcode carries a 0F escape.
            let b3 = base_val & 8 != 0 || rm_reg_val & 8 != 0 || plus_val & 8 != 0;
            let b4 = base_val & 16 != 0 || rm_reg_val & 16 != 0 || plus_val & 16 != 0;
            let mut b2 = ((dest_val & 16 != 0) as u8) << 6
                | ((index_val & 16 != 0) as u8) << 5
                | ((b4) as u8) << 4
                | ((w_bit) as u8) << 3
                | ((dest_val & 8 != 0) as u8) << 2
                | ((index_val & 8 != 0) as u8) << 1
                | (b3 as u8);
            // A leading 0F escape is consumed by the REX2 prefix
            // (bit 7 of the extension byte marks it).
            if opcode.first() == Some(&0x0f) {
                opcode.remove(0);
                b2 |= 0x80;
            }
            prefix.push(0xd5);
            prefix.push(b2);
        } else if rex != 0 || force_rex {
            prefix.push(0x40 | rex | (rex_bits as u8 & 7));
        }
    }
    let disp_shift = rm.as_ref().and_then(|(_, d)| d.disp_shift).or(evex_disp_shift).unwrap_or(0);
    let raw_rm = rm.map(|(op, _)| match op {
        RawOp::Reg(id) => RawRm::Reg(id),
        RawOp::Mem {
            base,
            index,
            scale,
            disp,
            rel,
            force_sib,
            ..
        } => RawRm::Mem {
            base,
            index,
            scale,
            disp,
            rel,
            force_sib,
        },
        RawOp::Imm(_) => unreachable!(),
    });
    Ok(Stmt::InsnRaw {
        prefix,
        opcode,
        reg_field,
        rm: raw_rm,
        imm,
        disp_shift,
        force_disp8,
        force_disp32,
        line: line_no,
    })
}
