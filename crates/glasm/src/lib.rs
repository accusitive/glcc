//! glasm: a native Rust assembler for glcc, ported from nasm.
//!
//! Pipeline: `parse`/`gas` turn source into statements, `assemble` runs
//! the multi-pass encoding loop over them (via the per-architecture
//! `Backend` from `arch`), and `elf` serializes the resulting module.

pub mod aarch64;
pub mod arch;
pub mod assemble;
pub mod coff;
mod common;
pub mod elf;
pub mod encoding;
pub mod expr;
#[cfg(feature = "text-asm")]
pub mod gas;
#[cfg(feature = "text-asm")]
pub use glasm_data::insns_gen;
/// Without `text-asm`, only the register table is compiled in: `regs`
/// and the raw-operand encoding in `assemble` need `REGS`, but nothing
/// pulls in the full generated instruction tables.
#[cfg(not(feature = "text-asm"))]
pub mod insns_gen {
    include!("regs_table.rs");
}
pub mod insn;
#[cfg(feature = "text-asm")]
pub mod parse;
pub mod ppc64;
pub mod regs;
pub mod riscv;
#[cfg(feature = "text-asm")]
pub mod table;
#[cfg(feature = "text-asm")]
pub mod x86;

pub use arch::Arch;
pub use assemble::{AsmError, Module};
pub use insn::Stmt;

/// Assembles nasm Intel-syntax source (x86_64 only) into an ELF64 object.
#[cfg(feature = "text-asm")]
pub fn assemble_to_elf64(src: &str) -> Result<Vec<u8>, Vec<AsmError>> {
    let stmts = parse::parse_module(src).map_err(|errs| errs.into_iter().map(|e| AsmError { line: e.line, msg: e.msg }).collect::<Vec<_>>())?;
    let module = assemble::assemble(&stmts, Arch::X86_64)?;
    elf::write_module_elf(&module, Arch::X86_64).map_err(|e| vec![AsmError { line: 0, msg: e }])
}

/// Without the `text-asm` feature there is no text assembler to call.
#[cfg(not(feature = "text-asm"))]
pub fn assemble_to_elf64(_src: &str) -> Result<Vec<u8>, Vec<AsmError>> {
    Err(vec![AsmError {
        line: 0,
        msg: "text assembly is disabled in this build (glasm `text-asm` feature)".to_string(),
    }])
}

#[cfg(all(test, feature = "text-asm"))]
mod regs_table_tests {
    /// The no-`text-asm` register table must not drift from the
    /// generated one it was extracted from.
    #[test]
    fn regs_table_matches_generated() {
        #[allow(dead_code)]
        mod shim {
            include!("regs_table.rs");
        }
        assert_eq!(shim::REGS.len(), crate::insns_gen::REGS.len());
        for (a, b) in shim::REGS.iter().zip(crate::insns_gen::REGS.iter()) {
            assert_eq!((a.name, a.flags, a.val), (b.name, b.flags, b.val));
        }
    }
}
