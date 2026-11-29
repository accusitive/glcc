//! Line program and file table: path splitting, file interning, and one
//! row sequence per function.

use std::path::Path;

use gimli::write::{Address, FileId, LineProgram, LineString};
use gimli::{Encoding, LineEncoding};
use glcc_mir as mir;
use glcc_mir::debug::Location;

use super::{FuncDebug, LoweredDebug};

/// Split a file path into `(dir, file)` for the line table. Absolute
/// paths keep their real directory; bare names land in `comp_dir`.
pub(super) fn split_dir_file<'a>(path: &'a str, comp_dir: &'a str) -> (&'a str, &'a str) {
    let p = Path::new(path);
    match (p.parent(), p.file_name()) {
        (Some(dir), Some(_)) if !dir.as_os_str().is_empty() => {
            let dir_s = dir.to_str().unwrap_or(comp_dir);
            let file_s = p.file_name().and_then(|f| f.to_str()).unwrap_or(path);
            if dir_s.is_empty() { (comp_dir, file_s) } else { (dir_s, file_s) }
        }
        _ => (comp_dir, path),
    }
}

pub(super) fn comp_dir_string() -> String {
    std::env::current_dir().map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|_| ".".to_string())
}

/// Register one module file table entry in the line program.
pub(super) fn intern_file(file_ids: &mut [Option<FileId>], line_prog: &mut LineProgram, files: &[mir::File], comp_dir: &str, index: u32) -> Option<FileId> {
    let slot = file_ids.get_mut(index as usize)?;
    if let Some(id) = *slot {
        return Some(id);
    }
    let path = files.get(index as usize)?.path.as_str();
    if path.is_empty() {
        return None;
    }
    let (dir, file) = split_dir_file(path, comp_dir);
    if file.is_empty() {
        return None;
    }
    // The working directory is index 0; reuse it for bare names so the
    // table stays small and `llvm-dwarfdump --verify` is happy.
    let dir_id = if dir == comp_dir {
        line_prog.default_directory()
    } else {
        line_prog.add_directory(LineString::String(dir.as_bytes().to_vec()))
    };
    let id = line_prog.add_file(LineString::String(file.as_bytes().to_vec()), dir_id, None);
    *slot = Some(id);
    Some(id)
}

/// Source map rows of one function, sorted, with locations resolved.
pub(super) fn resolve_rows(debug: &LoweredDebug, func: &FuncDebug) -> Vec<(u32, u32, Option<Location>)> {
    let mut rows: Vec<(u32, u32, Option<Location>)> = func.srclocs.iter().map(|row| (row.start, row.end, debug.location(row.loc))).collect();
    rows.sort_by_key(|row| row.0);
    rows
}

/// Build the line program for a module: the whole file table, then one
/// sequence per function. Offsets are relative to the function symbol,
/// so everything survives PIE and ASLR.
pub(super) fn build_line_program(debug: &LoweredDebug, module: &mir::Module, encoding: Encoding, comp_dir: &str, file_ids: &mut [Option<FileId>]) -> LineProgram {
    // File table: every file the module interned (declarations,
    // locations, and type references all resolve through it).
    let mut line_prog = LineProgram::new(
        encoding,
        LineEncoding::default(),
        LineString::String(comp_dir.as_bytes().to_vec()),
        None,
        LineString::String(b"glcc".to_vec()),
        None,
    );
    for index in 0..module.files.len() as u32 {
        intern_file(file_ids, &mut line_prog, &module.files, comp_dir, index);
    }

    for (sym_idx, func) in debug.funcs.iter().enumerate() {
        line_prog.begin_sequence(Some(Address::Symbol { symbol: sym_idx, addend: 0 }));
        let mut rows: Vec<(u32, FileId, u64, u64)> = Vec::new();
        for (start, _end, loc) in resolve_rows(debug, func) {
            let Some(loc) = loc else { continue };
            let Some(file) = intern_file(file_ids, &mut line_prog, &module.files, comp_dir, loc.file) else {
                continue;
            };
            rows.push((start, file, u64::from(loc.line), u64::from(loc.column)));
        }
        rows.sort_by_key(|r| r.0);
        // Prologue skipping: gdb/lldb guess `prologue_end` as the second
        // line row, so emit an initial row at the function start whose
        // `is_statement` differs from the body rows. Prologue bytes that
        // carry no srcloc stay covered by this row.
        if let Some((_, file, line, col)) = rows.first().copied() {
            line_prog.row().address_offset = 0;
            line_prog.row().file = file;
            line_prog.row().line = line;
            line_prog.row().column = col;
            line_prog.row().is_statement = false;
            line_prog.generate_row();
        }
        for (start, file, line, col) in rows {
            line_prog.row().address_offset = u64::from(start);
            line_prog.row().file = file;
            line_prog.row().line = line;
            line_prog.row().column = col;
            line_prog.row().is_statement = true;
            line_prog.generate_row();
        }
        line_prog.end_sequence(u64::from(func.size));
    }
    line_prog
}

#[cfg(test)]
mod tests {
    use super::split_dir_file;

    #[test]
    fn splits_absolute_and_relative_paths() {
        assert_eq!(split_dir_file("/usr/include/stdio.h", "/build"), ("/usr/include", "stdio.h"));
        assert_eq!(split_dir_file("src/main.c", "/build"), ("src", "main.c"));
        assert_eq!(split_dir_file("main.c", "/build"), ("/build", "main.c"));
        assert_eq!(split_dir_file("/main.c", "/build"), ("/", "main.c"));
    }

    #[test]
    fn empty_path_stays_in_comp_dir() {
        assert_eq!(split_dir_file("", "/build"), ("/build", ""));
    }
}
