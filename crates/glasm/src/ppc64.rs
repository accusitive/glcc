//! PowerPC64 object support for the native backend.
//!
//! The native code generator encodes instruction words directly; this
//! module only supplies the target identity (PowerPC64, big-endian) to
//! the ELF writer. The GAS frontend for PowerPC is not implemented yet:
//! `-fintegrated-as` stays unavailable for `--target=powerpc64-unknown-linux-gnu`.

use object::{Architecture, Endianness};

use crate::arch::{Backend, Insn};
use crate::assemble::{Fixup, Reloc, Section, Symbol};
use crate::encoding::Encoded;
use crate::expr::EvalCtx;

pub struct Ppc64Backend;

impl Backend for Ppc64Backend {
    fn encode(&self, _insn: &Insn, _ctx: &EvalCtx, _relax_state: u8) -> Result<Encoded, String> {
        Err("glasm: PowerPC64 assembly input is not supported".into())
    }

    fn finalize_all(&self, _sections: &mut [Section], _symbols: &mut Vec<Symbol>, _fixups: Vec<Fixup>, _relocs: &mut Vec<Reloc>) -> Result<(), Vec<String>> {
        Err(vec!["glasm: PowerPC64 assembly input is not supported".into()])
    }

    fn relax_step(&self, _fixup: &Fixup, _delta: i64, _state: u8) -> Option<u8> {
        None
    }

    fn object_arch(&self) -> Architecture {
        Architecture::PowerPc64
    }

    fn endianness(&self) -> Endianness {
        Endianness::Big
    }

    fn e_flags(&self) -> Option<u32> {
        // EF_PPC64_ABI = 1 selects ELFv1 (function descriptors).
        Some(1)
    }

    fn text_fill(&self) -> &'static [u8] {
        &[0x60, 0x00, 0x00, 0x00] // nop
    }
}
