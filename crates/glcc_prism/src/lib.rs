//! The prism shader backend.
//!
//! Prism is a C-subset shader language: the frontend checks the
//! prism profile, lowers to MIR like any other C, and this crate
//! turns the prepared MIR into a [shokado](https://github.com/shokado/shokado)
//! module (vendored in `vendor/shokado`, driven through a small C
//! shim). Shokado is now the shader IR: output is its text form
//! (`.sll`), its bytecode image (`.sbc`, consumable by the vendored
//! tools), or SPIR-V from shokado's own SPIR-V generator.
//!
//! Pipeline ([`emit`]): interface from the validated `Sema`
//! ([`interface`]), MIR prepared to full SSA ([`prep`]: inline
//! everything, promote all locals), then a structurizing walk
//! lowers the entry point to shokado IR ([`lower`]) which is
//! verified by shokado before rendering.

#[cfg(test)]
mod tests;

pub mod interface;
pub mod lower;
pub mod prep;
pub mod sys;
pub mod types;

use glcc_frontend::lexer::Interner;
use glcc_frontend::sema::Sema;

/// The shader output formats, selected by the driver's `--emit-*`
/// flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderTarget {
    /// Shokado IR text (`--emit-shokado`, `.sll`).
    Shokado,
    /// Shokado bytecode image (`--emit-sbc`, `.sbc`).
    Sbc,
    /// SPIR-V binary via shokado's generator (`--emit-spirv`, `.spv`).
    Spirv,
}

impl ShaderTarget {
    pub fn flag(self) -> &'static str {
        match self {
            ShaderTarget::Shokado => "--emit-shokado",
            ShaderTarget::Sbc => "--emit-sbc",
            ShaderTarget::Spirv => "--emit-spirv",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            ShaderTarget::Shokado => "sll",
            ShaderTarget::Sbc => "sbc",
            ShaderTarget::Spirv => "spv",
        }
    }
}

/// Compile one MIR module into `target`'s artifact.
/// Errors are driver-renderable messages; frontend diagnostics were
/// already reported by the time this runs.
pub fn emit(
    module: &glcc_mir::Module,
    sema: &Sema,
    interner: &Interner,
    target: ShaderTarget,
) -> Result<Vec<u8>, String> {
    let interface = interface::build(sema, interner)?;
    let prepared = prep::prepare(module)?;
    let func = prepared
        .funcs
        .iter()
        .find(|f| f.name == interface.entry)
        .ok_or_else(|| format!("prism: entry point '{}' has no definition", interface.entry))?;
    let mut skd = lower::run(&interface, &prepared, func)?;
    match target {
        ShaderTarget::Shokado => Ok(skd.print()?.into_bytes()),
        ShaderTarget::Sbc => skd.write_image(),
        ShaderTarget::Spirv => skd.gen_spirv(&interface.entry),
    }
}
