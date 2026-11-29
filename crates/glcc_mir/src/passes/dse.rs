//! Dead store elimination.

use crate::ir::{Block, Function, Inst, InstKind, Value};
use crate::pass::FunctionPass;

use super::{non_escaping_stack_slots, range_contains, ranges_may_overlap};

/// A later write that may cover an earlier one.
struct MemoryWrite {
    addr: Value,
    len: u64,
}

/// A later read that may observe an earlier write.
struct MemoryRead {
    addr: Value,
    len: u64,
}

fn write_covers(func: &Function, write_addr: Value, write_len: u64, addr: Value, len: u64) -> bool {
    if write_addr == addr {
        return write_len >= len;
    }
    let Some(write) = super::address_info(func, write_addr) else {
        return false;
    };
    let Some(target) = super::address_info(func, addr) else {
        return false;
    };
    if write.object != target.object {
        return false;
    }
    match (write.offset, target.offset) {
        (Some(write_offset), Some(target_offset)) => range_contains(write_offset, write_len, target_offset, len),
        _ => false,
    }
}

fn covered_by_later_write(writes: &[MemoryWrite], func: &Function, addr: Value, len: u64) -> bool {
    writes.iter().any(|write| write_covers(func, write.addr, write.len, addr, len))
}

fn read_after_write(reads: &[MemoryRead], func: &Function, non_escaping: &std::collections::HashSet<Value>, addr: Value, len: u64) -> bool {
    reads
        .iter()
        .any(|read| read.len > 0 && ranges_may_overlap(func, non_escaping, read.addr, read.len, addr, len))
}

/// A write makes later reads of the same bytes read the new value, so
/// those reads no longer keep earlier writes alive.
fn forget_covered_reads(reads: &mut Vec<MemoryRead>, func: &Function, addr: Value, len: u64) {
    reads.retain(|read| !write_covers(func, addr, len, read.addr, read.len));
}

/// Remove a memory write whose bytes are fully overwritten by a later
/// write in the same block, when no intervening read may observe it.
///
/// Writes are tracked backwards through the block. A read from a
/// different known object cannot alias; a read from an unknown pointer
/// may, so it keeps the write live. Calls and volatile/atomic accesses
/// are barriers: they may read anything, so earlier writes stay. An
/// extern explicitly marked as touching no program memory is the one
/// exception.
#[derive(Default)]
pub struct DeadStoreElim;

impl FunctionPass for DeadStoreElim {
    fn name(&self) -> &'static str {
        "dse"
    }

    fn run(&mut self, func: &mut Function) -> bool {
        let non_escaping = non_escaping_stack_slots(func);
        let mut dead = std::collections::HashSet::new();
        for index in 0..func.blocks.len() {
            let block = Block::from_usize(index);
            eliminate_dead_stores_in_block(func, block, &non_escaping, &mut dead);
        }
        if dead.is_empty() {
            return false;
        }
        for block in func.blocks.iter_mut() {
            block.insts.retain(|inst| !dead.contains(inst));
        }
        true
    }
}

fn eliminate_dead_stores_in_block(func: &Function, block: Block, non_escaping: &std::collections::HashSet<Value>, dead: &mut std::collections::HashSet<Inst>) {
    let insts = func.blocks[block].insts.clone();
    let mut writes: Vec<MemoryWrite> = Vec::new();
    let mut reads: Vec<MemoryRead> = Vec::new();
    for &inst in insts.iter().rev() {
        let data = &func.insts[inst];
        match &data.kind {
            InstKind::Load { addr, flags } => {
                if flags.volatile {
                    return;
                }
                let len = data.result.map(|value| func.values[value].ty.size_bytes()).unwrap_or(0);
                if len > 0 {
                    reads.push(MemoryRead { addr: *addr, len });
                }
            }
            InstKind::Store { addr, val, flags } => {
                if flags.volatile {
                    return;
                }
                let len = func.values[*val].ty.size_bytes();
                if len == 0 {
                    continue;
                }
                if covered_by_later_write(&writes, func, *addr, len) && !read_after_write(&reads, func, non_escaping, *addr, len) {
                    dead.insert(inst);
                }
                forget_covered_reads(&mut reads, func, *addr, len);
                writes.push(MemoryWrite { addr: *addr, len });
            }
            InstKind::Memcpy { dst, src, len } => {
                if *len == 0 {
                    continue;
                }
                let is_dead = covered_by_later_write(&writes, func, *dst, *len) && !read_after_write(&reads, func, non_escaping, *dst, *len);
                if is_dead {
                    dead.insert(inst);
                }
                forget_covered_reads(&mut reads, func, *dst, *len);
                if !is_dead {
                    reads.push(MemoryRead { addr: *src, len: *len });
                }
                writes.push(MemoryWrite { addr: *dst, len: *len });
            }
            InstKind::Memset { dst, len, .. } => {
                if *len == 0 {
                    continue;
                }
                if covered_by_later_write(&writes, func, *dst, *len) && !read_after_write(&reads, func, non_escaping, *dst, *len) {
                    dead.insert(inst);
                }
                forget_covered_reads(&mut reads, func, *dst, *len);
                writes.push(MemoryWrite { addr: *dst, len: *len });
            }
            InstKind::ExtractValue { agg, .. } | InstKind::InsertValue { agg, .. } => {
                let len = func.values[*agg].ty.size_bytes();
                if len > 0 {
                    reads.push(MemoryRead { addr: *agg, len });
                }
            }
            kind if kind.is_pure() => {}
            InstKind::Udiv(..) | InstKind::Sdiv(..) | InstKind::Urem(..) | InstKind::Srem(..) => {}
            InstKind::CallExtern { target, .. } => {
                let effect = func.extern_effect(*target);
                if effect.reads || effect.writes {
                    return;
                }
            }
            _ => return,
        }
    }
}
