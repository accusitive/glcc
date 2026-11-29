//! Directive and section parsing.

use super::GTok;
use super::cursor::GToks;
use super::labels::NumLabels;
use crate::arch::Arch;
use crate::expr::Expr;
use crate::insn::{DataItem, Stmt};

// ---------------------------------------------------------------------
// Directives
// ---------------------------------------------------------------------

const IGNORED_DIRECTIVES: &[&str] = &[
    "file",
    "ident",
    "size",
    "type",
    "local",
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
];

/// `.word` is 2 bytes on x86 and 4 bytes on the fixed-width ISAs, like
/// GNU as.
fn data_directives(arch: Arch) -> &'static [(&'static str, u8)] {
    match arch {
        Arch::X86_64 => &[("byte", 1), ("half", 2), ("word", 2), ("short", 2), ("value", 2), ("2byte", 2), ("long", 4), ("int", 4), ("4byte", 4), ("quad", 8), ("8byte", 8)],
        // GNU as calls the 2-byte directive `.hword` on AArch64 and
        // `.half` on RISC-V.
        Arch::Aarch64 => &[("byte", 1), ("hword", 2), ("half", 2), ("short", 2), ("value", 2), ("word", 4), ("long", 4), ("int", 4), ("quad", 8), ("xword", 8)],
        _ => &[("byte", 1), ("half", 2), ("hword", 2), ("short", 2), ("value", 2), ("word", 4), ("long", 4), ("int", 4), ("quad", 8), ("xword", 8)],
    }
}

fn directive_name(word: &str) -> &str {
    word.trim_start_matches('.')
}

pub(crate) fn parse_directive(g: &[GTok], line_no: u32, lineno: usize, numlabels: &NumLabels, arch: Arch) -> Result<Stmt, String> {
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
        // Instruction width selectors; only 64-bit encodings exist here.
        "code16" => Ok(Stmt::Bits(16, line_no)),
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
        "previous" => Ok(Stmt::Previous(line_no)),
        "popsection" => Ok(Stmt::PopSection(line_no)),
        "set" => {
            let Some(GTok::Ident(name)) = t.bump().cloned() else {
                return Err("expected symbol name after .set".into());
            };
            if !t.eat_punct(",") {
                return Err("expected `,' after .set symbol".into());
            }
            let value = t.expr(lineno, numlabels)?;
            Ok(Stmt::Set { name, value, line: line_no })
        }
        "globl" | "global" | "weak" | "extern" => {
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
            let v = t.expr(lineno, numlabels)?;
            Ok(Stmt::Align(v, line_no))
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
            Ok(Stmt::Align(bytes, line_no))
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
        d if data_directives(arch).iter().any(|(n, _)| *n == d) => {
            let size = data_directives(arch).iter().find(|(n, _)| *n == d).unwrap().1;
            let mut items = Vec::new();
            loop {
                items.push(DataItem::Expr(t.expr(lineno, numlabels)?));
                if !t.eat_punct(",") {
                    break;
                }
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
                    Some(GTok::Int(v)) => *v as i64,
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
        d if IGNORED_DIRECTIVES.contains(&d) => Ok(Stmt::Bits(64, line_no)),
        d if d.starts_with("cfi_") => Ok(Stmt::Bits(64, line_no)),
        d if d.starts_with("stab") => Ok(Stmt::Bits(64, line_no)),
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
    if t.eat_punct(",") {
        if let Some(GTok::Str(flags)) = t.bump() {
            for c in flags {
                match c {
                    b'w' | b'a' => write = true,
                    b'x' => exec = true,
                    b'M' | b'S' | b'G' | b'T' => {}
                    _ => {}
                }
            }
        }
        if t.eat_punct(",") {
            if let Some(GTok::Ident(ty)) = t.bump() {
                if ty.contains("nobits") || ty.contains("NOBITS") {
                    nobits = true;
                }
            }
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
    } else if name.starts_with(".data") {
        write = true;
    } else if base.is_empty() {
        write = true;
    }
    let align = None;
    Ok(crate::insn::SectionSpec {
        name: name.clone(),
        flags: crate::insn::SectionFlags::Custom { write, exec, nobits, align },
        align: None,
    })
}
