//! Pre-`main` constructors (`.init_array` on ELF, `.ctors` on mingw COFF).
//!
//! [`glcc_mir::ir::Module::init_funcs`] names the functions that must
//! run before `main`; this module appends the object-level table to a
//! finished [`ObjectProduct`], the way the driver's `winunwind` module
//! appends `.pdata`/`.xdata`. Each entry is one 8-byte function pointer
//! patched with an absolute relocation against the function symbol. The
//! section lists the MIR constructors in order, and the linker
//! concatenates per-TU sections in link order, so the final run order
//! matches source order across the program.
//!
//! mingw-w64 takes its constructor list from `.ctors` as well, although
//! the spelling comes from the GCC/binutils legacy rather than ELF: the
//! GNU linker script brackets `.ctors` with `__CTOR_LIST__`/`__CTOR_END__`
//! and the mingw CRT's `__main` walks them before calling `main`. MSVC
//! instead uses `.CRT$XCU` and a CRT that scans it, so this table is
//! emitted only for GNU-flavoured Windows targets (the caller decides).

use cranelift_module::FuncId;
use cranelift_object::ObjectProduct;
use cranelift_object::object::{BinaryFormat, RelocationEncoding, RelocationFlags, RelocationKind, SectionKind};
use cranelift_object::object::write::{Object, Relocation};

/// LP64: one pointer-width slot per constructor.
const PTR_SIZE: u64 = 8;

/// Which link-time constructor table a target's runtime walks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitTable {
    /// ELF `.init_array`, collected by every ELF linker script.
    InitArray,
    /// mingw COFF `.ctors`, bracketed by `__CTOR_LIST__`/`__CTOR_END__`
    /// in the GNU linker script; the mingw CRT's `__main` walks it.
    Ctors,
}

/// Append the constructor table with one relocated function pointer per
/// id, in slice order. A non-empty list on an object format without a
/// table is an error the caller reports as a warning, like winunwind.
pub fn emit_init_table(product: &mut ObjectProduct, init_funcs: &[FuncId], table: InitTable) -> Result<(), String> {
    if init_funcs.is_empty() {
        return Ok(());
    }
    let format = product.object.format();
    let section_name: &[u8] = match (format, table) {
        (BinaryFormat::Elf, InitTable::InitArray) => b".init_array",
        // mingw emits the same 8-byte pointer slots gcc does, under the
        // legacy binutils spelling its linker script and CRT understand.
        (BinaryFormat::Coff, InitTable::Ctors) => b".ctors",
        _ => return Err(format!("no {table:?} emission for {format:?} objects")),
    };
    let symbols: Vec<_> = init_funcs.iter().map(|id| product.function_symbol(*id)).collect();
    let object: &mut Object = &mut product.object;
    // `SectionKind::Data` maps to SHF_ALLOC | SHF_WRITE on ELF and to
    // initialized read/write data on COFF; both linkers collect the
    // section by name.
    let section = object.add_section(Vec::new(), section_name.to_vec(), SectionKind::Data);
    let data = vec![0u8; init_funcs.len() as usize * PTR_SIZE as usize];
    object.append_section_data(section, &data, PTR_SIZE);
    for (i, symbol) in symbols.into_iter().enumerate() {
        object
            .add_relocation(
                section,
                Relocation {
                    offset: i as u64 * PTR_SIZE,
                    symbol,
                    addend: 0,
                    flags: RelocationFlags::Generic {
                        kind: RelocationKind::Absolute,
                        encoding: RelocationEncoding::Generic,
                        size: 64,
                    },
                },
            )
            .map_err(|e| format!("cannot add constructor-table relocation: {e}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;

