//! Operand and immediate helpers shared by the RISC-V and AArch64
//! encoders. Anything with architecture-specific semantics stays in the
//! backend module.

/// Reject an instruction whose operand count is not exactly `n`.
pub(crate) fn expect_ops<T>(ops: &[T], n: usize, mn: &str) -> Result<(), String> {
    if ops.len() != n {
        return Err(format!("`{mn}': expected {n} operands, got {}", ops.len()));
    }
    Ok(())
}

/// Reject an instruction with fewer than `n` operands.
pub(crate) fn expect_ops_min<T>(ops: &[T], n: usize, mn: &str) -> Result<(), String> {
    if ops.len() < n {
        return Err(format!("`{mn}': too few operands"));
    }
    Ok(())
}

/// The standard error for an operand shape the instruction rejects.
pub(crate) fn err_op(mn: &str) -> String {
    format!("`{mn}': bad operand forms")
}

/// Sign-extend the low `bits` of `v`.
pub(crate) fn sign_extend(v: i64, bits: u32) -> i64 {
    let shift = 64 - bits;
    (v << shift) >> shift
}

/// Whether `v` fits in a signed `bits`-bit field.
pub(crate) fn fits_signed(v: i64, bits: u32) -> bool {
    sign_extend(v, bits) == v
}
