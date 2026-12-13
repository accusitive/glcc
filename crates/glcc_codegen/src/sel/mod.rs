//! Instruction selection: the generic driver plus the declarative
//! pattern table. Selection walks MIR blocks in order; each instruction
//! goes through the target's `select_custom` hook first, then the
//! ordered pattern table. Patterns map one MIR instruction to one or
//! more machine instructions; fused shapes (compare + branch, calls)
//! belong in the hook, where they see their context.

use std::collections::HashMap;

use glcc_mir::{Const, Def, Function, Inst, InstKind, Terminator, Value};
use smallvec::{SmallVec, smallvec};

use crate::isa::TargetIsa;
use crate::machine::{BlockId, MBlock, MFunction, MInst, OpId, Operand, Reg, VReg, Width};

/// One selection pattern: match a MIR instruction of `kind` whose
/// result type and operand shapes satisfy the predicates, then emit the
/// template list. Patterns are tried in table order; first match wins,
/// so more specific patterns go first.
pub struct Pattern {
    pub kind: InstKind,
    /// Result must be a scalar integer/pointer/bool of at most this
    /// many bits (excludes aggregates; `None` accepts any type).
    pub res_max: Option<u32>,
    pub lhs: Shape,
    pub rhs: Shape,
    pub emit: Vec<Emit>,
}

/// Operand shape predicates.
#[derive(Clone, Copy)]
pub enum Shape {
    Any,
    /// A constant with value in the inclusive range.
    ConstIn(i64, i64),
    ConstIs(i64),
    /// Must not be a constant (so a rematerialization doesn't obscure a
    /// cheaper register form).
    NonConst,
}

/// One machine instruction emitted by a pattern.
pub struct Emit {
    pub op: OpId,
    pub width: EmitWidth,
    pub slots: Vec<SlotSel>,
}

pub enum EmitWidth {
    /// Width of the MIR result type; patterns emitting into a
    /// result-less instruction must use another variant.
    Result,
    /// Width of operand `n`'s type (e.g. a store's stored value).
    OfOpnd(u8),
    Fixed(crate::machine::Width),
}

/// A slot of the emitted instruction, mapped from the matched MIR
/// instruction. Operand indices follow `for_each_operand` order.
pub enum SlotSel {
    /// The result value's register.
    Result,
    Opnd(u8),
    /// Operand `n`'s constant value as an immediate (patterns using it
    /// must predicate the shape with `Shape::ConstIn`).
    OpndImm(u8),
    Imm(i64),
    /// Memory reference through operand `n`'s address (a vreg base, or
    /// a frame slot directly for allocas).
    MemOf(u8),
}

pub struct PatternTable {
    pub patterns: &'static [Pattern],
}

/// Byte offset and type of element `index` of an aggregate that
/// `ExtractValue`/`InsertValue` can address. Wide integers expose their
/// 64-bit limbs.
pub fn aggregate_field(ty: &glcc_mir::Ty, index: u32) -> (u64, glcc_mir::Ty) {
    match ty {
        glcc_mir::Ty::Struct { fields, offsets, .. } => (*offsets.get(index as usize).unwrap_or_else(|| panic!("aggregate index {index} out of range for {ty:?}")), fields[index as usize].clone()),
        glcc_mir::Ty::Array { elem, .. } => (elem.size_bytes() * index as u64, (**elem).clone()),
        glcc_mir::Ty::WideInt { .. } => (index as u64 * (glcc_mir::ty::LIMB_BITS / 8) as u64, ty.limb_ty(index)),
        other => panic!("glcc native backend: aggregate element through {other:?}"),
    }
}

/// Where a MIR value lives during selection: a virtual register, or a
/// frame slot for an alloca (used directly as memory bases; vregs only
/// materialize when the address itself is needed).
#[derive(Clone, Copy, Debug)]
pub enum ValLoc {
    Reg(VReg),
    Slot(u32),
}

/// Per-function selection state. The target's hooks and the pattern
/// emitter both go through `FuncSel` for value registers and emission.
pub struct FuncSel<'a> {
    pub isa: &'static dyn TargetIsa,
    /// The enclosing module (signatures of callees and externs).
    pub module: &'a glcc_mir::Module,
    /// The function being selected, for asm symbol retargeting.
    pub func_id: Option<glcc_mir::Func>,
    pub f: MFunction,
    locs: HashMap<Value, ValLoc>,
    next_vreg: u32,
    vreg_class: Vec<crate::machine::RegClass>,
    cur: BlockId,
    /// The MIR entry block: materializations there dominate the whole
    /// function, so their vregs may be cached globally (see value_loc).
    mir_entry: BlockId,
    /// Constants already materialized in the current block, by value.
    block_consts: HashMap<Value, VReg>,
    /// Slot addresses already materialized in the current block, by
    /// value (see `value_vreg`).
    block_slot_addrs: HashMap<Value, VReg>,
    /// Wide-float constants (F80/F128) have no immediate form: each one
    /// gets a 16-byte frame image filled in the entry block, and its
    /// materialization is a `movups` load from that slot.
    wide_const_slots: HashMap<Value, u32>,
    /// Variadic definitions: frame slot of the 176-byte register save
    /// area (6*8 GP + 8*16 FP), set by the Entry hook.
    pub va_save_slot: Option<u32>,
    /// Byte offset of the overflow arguments relative to rbp.
    pub va_overflow_disp: i64,
    /// Initial gp_offset / fp_offset fields of the va_list tag.
    pub va_gp_off: i64,
    pub va_fp_off: i64,
    /// For memory-class (sret) returns: the vreg holding the hidden
    /// out-pointer, pinned at entry.
    pub sret_loc: Option<VReg>,
    /// Values whose computation was folded into a consumer (compare +
    /// branch fusion).
    fused: std::collections::HashSet<Value>,
    /// Use counts for every MIR value, computed once per function in
    /// `FuncSel::new` with exactly `Function::use_count` semantics
    /// (every arena instruction plus every block terminator, whether
    /// or not the instruction is still resident in a block). Reading
    /// a count is O(1); scanning the whole function per branch was
    /// O(func) per call and quadratic in big functions.
    use_counts: Vec<u32>,
    /// Source position of the MIR instruction currently being selected;
    /// appended instructions inherit it.
    cur_loc: Option<glcc_mir::Location>,
    /// `-mcmodel=kernel`: use 32-bit absolute symbol addresses.
    pub kernel_code_model: bool,
    /// Position-independent code: external data addresses come from
    /// the GOT where the target supports it (x86-64 ELF).
    pub pic: bool,
    /// Float-constant pool symbols by (bits, is_f64); empty when the
    /// target has no pool loads.
    pub float_pool: HashMap<(u64, bool), &'static str>,
}

/// Pool symbol name for a float constant.
fn float_pool_name(bits: u64, is_f64: bool) -> String {
    format!(".Lglcc_fc{}{:x}", if is_f64 { "d" } else { "s" }, bits)
}

/// Every float constant the module needs pooled, deduplicated and
/// sorted: (symbol name, little-endian image bytes). Always
/// includes the sign/abs masks `fneg`/`fabs` flip and clear with.
pub fn float_pool_entries(module: &glcc_mir::Module) -> Vec<(String, Vec<u8>)> {
    let mut seen: std::collections::BTreeMap<(bool, u64), Vec<u8>> = std::collections::BTreeMap::new();
    let add = |bits: u64, is_f64: bool, seen: &mut std::collections::BTreeMap<(bool, u64), Vec<u8>>| {
        let (bits, bytes): (u64, Vec<u8>) = if is_f64 { (bits, bits.to_le_bytes().to_vec()) } else { (bits & 0xFFFF_FFFF, (bits as u32).to_le_bytes().to_vec()) };
        seen.entry((is_f64, bits)).or_insert(bytes);
    };
    // Sign and abs masks are always pooled: `fneg` flips with the
    // first pair, `fabs` clears with the second. They are padded to
    // 16 bytes because packed `xorpd`/`andpd` read a full XMM operand
    // (the zero high half keeps the upper lane untouched).
    let mut mask16 = |bits: u64, is_f64: bool, seen: &mut std::collections::BTreeMap<(bool, u64), Vec<u8>>| {
        let mut bytes: Vec<u8> = if is_f64 { bits.to_le_bytes().to_vec() } else { (bits as u32).to_le_bytes().to_vec() };
        bytes.resize(16, 0);
        seen.entry((is_f64, bits)).or_insert(bytes);
    };
    mask16(0x8000_0000, false, &mut seen);
    mask16(0x8000_0000_0000_0000, true, &mut seen);
    mask16(0x7FFF_FFFF, false, &mut seen);
    mask16(0x7FFF_FFFF_FFFF_FFFF, true, &mut seen);
    // 2^63 biases for the unsigned float->int conversion sequence
    // (convert x - 2^63 and select it when x >= 2^63).
    add(0x43E0_0000_0000_0000, true, &mut seen);
    add(0x5F00_0000, false, &mut seen);
    for func in module.funcs.iter() {
        for (v, _) in func.values.iter_enumerated() {
            let data = &func.values[v];
            let is_f64 = match &data.ty {
                glcc_mir::Ty::Float(glcc_mir::FloatKind::F64) => Some(true),
                glcc_mir::Ty::Float(glcc_mir::FloatKind::F32) => Some(false),
                _ => None,
            };
            if let Some(is_f64) = is_f64 {
                match &data.def {
                    Def::Const(Const::Float { bits, .. }) => add(*bits as u64, is_f64, &mut seen),
                    Def::Const(Const::Undef | Const::Null | Const::Zero) => add(0, is_f64, &mut seen),
                    _ => {}
                }
            }
        }
    }
    seen.into_iter().map(|((is_f64, bits), bytes)| (float_pool_name(bits, is_f64), bytes)).collect()
}

impl<'a> FuncSel<'a> {
    fn new(isa: &'static dyn TargetIsa, module: &'a glcc_mir::Module, func_id: Option<glcc_mir::Func>, mir: &Function, kernel_code_model: bool, pic: bool) -> Self {
        let mut eh_type_table = Vec::new();
        for block in mir.blocks.iter() {
            let Some(clauses) = &block.lpad else { continue };
            for clause in clauses {
                match clause {
                    glcc_mir::LpadClause::Catch(global) => eh_type_table.push(Some(*global)),
                    glcc_mir::LpadClause::CatchAll => eh_type_table.push(None),
                    glcc_mir::LpadClause::Cleanup => {}
                }
            }
        }
        // A pad's LSDA action chain names type-table entries the same way
        // `EhTypeId` derives selectors: the first entry for that type.
        let type_index = |clause: &glcc_mir::LpadClause| -> u32 {
            match clause {
                glcc_mir::LpadClause::Cleanup => 0,
                glcc_mir::LpadClause::Catch(global) => eh_type_table.iter().position(|entry| entry.as_ref() == Some(global)).map_or(0, |i| i as u32 + 1),
                glcc_mir::LpadClause::CatchAll => eh_type_table.iter().position(Option::is_none).map_or(0, |i| i as u32 + 1),
            }
        };
        let eh_chains: Vec<SmallVec<[u32; 4]>> = mir
            .blocks
            .iter()
            .map(|block| block.lpad.as_ref().map(|clauses| clauses.iter().map(type_index).collect()).unwrap_or_default())
            .collect();
        let mut f = MFunction {
            name: mir.name.clone(),
            local: mir.local,
            weak: mir.weak,
            blocks: Vec::with_capacity(mir.blocks.len()),
            frame: Default::default(),
            num_vregs: 0,
            vreg_class: Vec::new(),
            value_slots: Vec::new(),
            personality: mir.personality,
            eh_type_table,
            refptrs: Vec::new(),
        };
        for chain in eh_chains {
            f.blocks.push(MBlock {
                params: Vec::new(),
                insts: Vec::new(),
                succs: SmallVec::new(),
                unwind_succs: SmallVec::new(),
                eh_filters: chain,
            });
        }
        // One pass over every block; see the `use_counts` field. Only
        // instructions still listed in a block emit machine code, so
        // operands of arena entries that earlier passes deleted must not
        // count: they would hide single-use compares from fusion.
        let mut use_counts = vec![0u32; mir.values.len()];
        for block in mir.blocks.iter() {
            for &inst in &block.insts {
                mir.insts[inst].kind.for_each_operand(&mut |o| use_counts[o.index()] += 1);
            }
            if let Some(term) = &block.term {
                term.for_each_operand(&mut |o| use_counts[o.index()] += 1);
            }
        }
        FuncSel {
            isa,
            module,
            func_id,
            f,
            locs: HashMap::new(),
            next_vreg: 0,
            vreg_class: Vec::new(),
            cur: 0,
            mir_entry: mir.entry.index() as BlockId,
            block_consts: HashMap::new(),
            block_slot_addrs: HashMap::new(),
            wide_const_slots: HashMap::new(),
            va_save_slot: None,
            va_overflow_disp: 0,
            va_gp_off: 0,
            va_fp_off: 48,
            sret_loc: None,
            fused: std::collections::HashSet::new(),
            use_counts,
            cur_loc: None,
            kernel_code_model,
            pic,
            float_pool: if isa.float_pool_load_ops().is_some() {
                float_pool_entries(module)
                    .into_iter()
                    .map(|(name, bytes)| {
                        let is_f64 = name.starts_with(".Lglcc_fcd");
                        let bits = u64::from_str_radix(&name[".Lglcc_fc".len() + 1..], 16).expect("pool name shape");
                        let _ = bytes;
                        ((bits, is_f64), Box::leak(name.into_boxed_str()) as &'static str)
                    })
                    .collect()
            } else {
                HashMap::new()
            },
        }
    }

    /// Precomputed use count for `v`: O(1) lookup into the table
    /// built in `FuncSel::new`. Counts only instructions that will be
    /// emitted, so deleted arena entries cannot inflate a use count.
    pub fn use_count(&self, v: Value) -> usize {
        self.use_counts.get(v.index()).copied().unwrap_or(0) as usize
    }

    pub fn alloc_vreg(&mut self) -> VReg {
        self.alloc_vreg_class(crate::machine::RegClass::Gpr)
    }

    pub fn alloc_vreg_class(&mut self, class: crate::machine::RegClass) -> VReg {
        let v = VReg(self.next_vreg);
        self.next_vreg += 1;
        self.vreg_class.push(class);
        v
    }

    fn value_class(isa: &'static dyn crate::isa::TargetIsa, ty: &glcc_mir::Ty) -> crate::machine::RegClass {
        match ty {
            glcc_mir::Ty::Float(_) => crate::machine::RegClass::Vec,
            glcc_mir::Ty::Vector { .. } => isa.vector_class(),
            _ => crate::machine::RegClass::Gpr,
        }
    }

    /// The register holding `v`, creating (and for constants,
    /// materializing in the current block) as needed.
    pub fn value_vreg(&mut self, mir: &Function, v: Value) -> VReg {
        match self.value_loc(mir, v) {
            ValLoc::Reg(vr) => vr,
            ValLoc::Slot(slot) => {
                // A slot's address is rematerializable, but its vreg is
                // only valid in the block that defines it. MIR block
                // order is not dominance order (an exit block can be
                // selected before the loop body that first uses an
                // aggregate), so cache the address for the rest of the
                // block only, and globally just from the entry block.
                if let Some(vr) = self.block_slot_addrs.get(&v) {
                    return *vr;
                }
                let vr = self.alloc_vreg();
                self.emit(MInst::new(
                    self.isa.lea_op(),
                    crate::machine::Width::W64,
                    smallvec![
                        Operand::Reg(Reg::V(vr)),
                        Operand::Mem(crate::machine::MemOperand {
                            base: Some(Reg::FI(slot)),
                            index: None,
                            scale: 0,
                            disp: 0,
                            sym: None
                        })
                    ],
                ));
                if self.cur == self.mir_entry {
                    self.locs.insert(v, ValLoc::Reg(vr));
                } else {
                    self.block_slot_addrs.insert(v, vr);
                }
                vr
            }
        }
    }

    pub fn value_loc(&mut self, mir: &Function, v: Value) -> ValLoc {
        if let Some(loc) = self.locs.get(&v) {
            return *loc;
        }
        let data = &mir.values[v];
        match data.def {
            Def::Const(_) => {
                if let Some(vr) = self.block_consts.get(&v) {
                    return ValLoc::Reg(*vr);
                }
                let vr = self.alloc_vreg_class(Self::value_class(self.isa, &mir.values[v].ty));
                if vr.0 == 9 && std::env::var_os("GLCC_RA_DEBUG").is_some() {
                    eprintln!("SEL DEBUG: MIR const {:?} (def {:?}) -> vreg 9 (materialize)", v, mir.values[v].def);
                }
                self.materialize_const(mir, v, vr);
                self.block_consts.insert(v, vr);
                // Only an entry-block materialization dominates the
                // whole function; elsewhere the vreg is valid within
                // this block alone (block_consts clears per block).
                if self.cur == self.mir_entry {
                    self.locs.insert(v, ValLoc::Reg(vr));
                }
                ValLoc::Reg(vr)
            }
            Def::Inst(_) | Def::Param(..) => {
                let vr = self.alloc_vreg_class(Self::value_class(self.isa, &mir.values[v].ty));
                if vr.0 == 9 && std::env::var_os("GLCC_RA_DEBUG").is_some() {
                    eprintln!("SEL DEBUG: MIR value {:?} (def {:?}) -> vreg 9", v, mir.values[v].def);
                }
                self.locs.insert(v, ValLoc::Reg(vr));
                ValLoc::Reg(vr)
            }
        }
    }

    /// Memory operand reading `v`'s address as its base: allocas turn
    /// into frame-slot bases directly, everything else into a vreg.
    pub fn mem_of(&mut self, mir: &Function, v: Value) -> crate::machine::MemOperand {
        let base = match self.value_loc(mir, v) {
            ValLoc::Slot(s) => Reg::FI(s),
            ValLoc::Reg(vr) => Reg::V(vr),
        };
        crate::machine::MemOperand {
            base: Some(base),
            index: None,
            scale: 0,
            disp: 0,
            sym: None,
        }
    }

    fn materialize_const(&mut self, mir: &Function, v: Value, dst: VReg) {
        let ty = &mir.values[v].ty;
        // Wide floats have no immediate form: read the pre-filled
        // 16-byte frame image (see `prepare_aggregate_constants`).
        if is_wide_float(ty) {
            let slot = self.wide_const_slots.get(&v).copied().expect("wide-float constant slot prepared");
            let op = self.isa.wide_float_load_op().expect("target has no wide-float load");
            self.emit(MInst::new(
                op,
                Width::W64,
                smallvec![
                    Operand::Reg(Reg::V(dst)),
                    Operand::Mem(crate::machine::MemOperand {
                        base: Some(Reg::FI(slot)),
                        index: None,
                        scale: 0,
                        disp: 0,
                        sym: None
                    }),
                ],
            ));
            return;
        }
        // Float constants ride an integer immediate into a GPR, then a
        // GPR→vector-register bitcast move; there is no SSE immediate
        // form. The width follows the value's precision: on PowerPC the
        // FPR holds double-format values, so F32 needs the single
        // conversion (`lfs`) rather than a raw double load.
        //
        // An undef (or null) float is the zero payload: EDG ends a
        // non-void function with an unreachable `ret undef`, which appears
        // for `long double` results (e.g. the bridge's float folding
        // helpers) and must not stop selection.
        let float_bits = match &mir.values[v].def {
            Def::Const(Const::Float { bits, .. }) => Some(*bits),
            Def::Const(Const::Undef | Const::Null | Const::Zero) if matches!(ty, glcc_mir::Ty::Float(_)) => Some(0),
            _ => None,
        };
        if let Some(bits) = float_bits {
            let bits = bits as i64;
            let width = match ty {
                glcc_mir::Ty::Float(glcc_mir::FloatKind::F32) => crate::machine::Width::W32,
                _ => crate::machine::Width::W64,
            };
            // Pool load: one RIP-relative load with the constant's
            // bytes in .rdata, foldable into the consuming float op.
            let is_f64 = width == crate::machine::Width::W64;
            let key_bits = if is_f64 { bits as u64 } else { bits as u64 & 0xFFFF_FFFF };
            if let (Some((op32, op64)), Some(name)) = (self.isa.float_pool_load_ops(), self.float_pool.get(&(key_bits, is_f64))) {
                let op = if is_f64 { op64 } else { op32 };
                self.emit(MInst::new(
                    op,
                    width,
                    smallvec::smallvec![
                        Operand::Reg(Reg::V(dst)),
                        Operand::Mem(crate::machine::MemOperand {
                            base: None,
                            index: None,
                            scale: 0,
                            disp: 0,
                            sym: Some(crate::machine::SymOperand {
                                target: crate::machine::SymTarget::Named(name),
                                reloc: crate::machine::RelocKind::PcRel32,
                                addend: 0,
                            }),
                        }),
                    ],
                ));
                return;
            }
            let gpr = self.alloc_vreg();
            self.emit(MInst::new(self.isa.const_move_op(bits), width, smallvec![Operand::Reg(Reg::V(gpr)), Operand::Imm(bits)]));
            self.emit(MInst::new(self.isa.gpr_to_vec_op(), width, smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(gpr))]));
            return;
        }
        let value = match &mir.values[v].def {
            Def::Const(Const::Int { value, .. }) => match *value {
                v if v >= i64::MIN as i128 && v <= i64::MAX as i128 => v as i64,
                // Unsigned constants above i64::MAX are still one
                // machine word; encode their two's-complement bits.
                v if v >= 0 && v <= u64::MAX as i128 => v as u64 as i64,
                _ => panic!("glcc native backend: 65+-bit constant not yet supported"),
            },
            // Undef and Null are both zero: an undef read is allowed
            // to yield any value of the type.
            Def::Const(Const::Null) | Def::Const(Const::Undef) => 0,
            d => panic!("glcc native backend: unsupported constant {d:?}"),
        };
        let bits = match ty {
            glcc_mir::Ty::Int { bits } | glcc_mir::Ty::Ptr { bits, .. } => *bits,
            glcc_mir::Ty::Bool => 8,
            t => panic!("glcc native backend: unsupported constant type {t:?} in {}", mir.name),
        };
        let width = match bits {
            b if b <= 8 => crate::machine::Width::W8,
            b if b <= 16 => crate::machine::Width::W16,
            b if b <= 32 => crate::machine::Width::W32,
            _ => crate::machine::Width::W64,
        };
        let zero = self.isa.zero_reg_op();
        let (op, ops) = match zero {
            Some(zero) if value == 0 => (zero, smallvec![Operand::Reg(Reg::V(dst))]),
            _ => (self.isa.const_move_op(value), smallvec![Operand::Reg(Reg::V(dst)), Operand::Imm(value)]),
        };
        self.emit(MInst::new(op, width, ops));
    }

    /// Append to the current block.
    pub fn emit(&mut self, mut inst: MInst) {
        if inst.loc.is_none() {
            inst.loc = self.cur_loc;
        }
        self.f.blocks[self.cur as usize].insts.push(inst);
    }

    pub fn cur_block(&self) -> BlockId {
        self.cur
    }

    pub fn slot(&mut self, size: u32, align: u32) -> u32 {
        self.f.frame.slots.push(crate::machine::Slot { size, align, offset: 0 });
        (self.f.frame.slots.len() - 1) as u32
    }

    /// Emit a block-ending branch instruction. `targets` and per-edge
    /// argument vregs flow to the allocator and the encoder.
    pub fn emit_branch(&mut self, inst: MInst, targets: &[BlockId], args: &[&[VReg]]) {
        assert_eq!(targets.len(), args.len(), "branch targets/args mismatch");
        let b = self.cur as usize;
        self.f.blocks[b].succs = targets.iter().copied().collect();
        let loc = inst.loc.or(self.cur_loc);
        self.f.blocks[b].insts.push(MInst {
            branch: Some(crate::machine::BranchInfo {
                targets: targets.iter().copied().collect(),
                args: args.iter().map(|a| a.iter().copied().collect()).collect(),
            }),
            loc,
            ..inst
        });
    }

    /// Record an unwind-only edge from the current block. No branch
    /// instruction carries it; the register allocator treats it as a CFG
    /// successor so values used in the landing pad stay live (and thus
    /// out of caller-saved registers) across the invoking call.
    pub fn add_unwind_edge(&mut self, dest: BlockId) {
        let b = self.cur as usize;
        if !self.f.blocks[b].unwind_succs.contains(&dest) {
            self.f.blocks[b].unwind_succs.push(dest);
        }
    }

    /// Debug: note direct alloc_vreg callers.
    pub fn alloc_vreg_note(&mut self, tag: &'static str) -> VReg {
        let v = self.alloc_vreg();
        if v.0 == 9 && std::env::var_os("GLCC_RA_DEBUG").is_some() {
            eprintln!("SEL DEBUG: {tag} -> vreg 9");
        }
        v
    }

    /// Append an empty block (used for synthesized control flow, e.g.
    /// switch chains); the caller emits into it with `set_cur`.
    pub fn new_block(&mut self) -> BlockId {
        self.f.blocks.push(MBlock {
            params: Vec::new(),
            insts: Vec::new(),
            succs: SmallVec::new(),
            unwind_succs: SmallVec::new(),
            eh_filters: SmallVec::new(),
        });
        (self.f.blocks.len() - 1) as BlockId
    }

    pub fn set_cur(&mut self, block: BlockId) {
        self.cur = block;
    }

    /// Map a MIR value to a frame slot (parameters homed in a slot).
    pub fn set_slot(&mut self, v: Value, slot: u32) {
        self.locs.insert(v, ValLoc::Slot(slot));
        self.note_slot(v, slot);
    }

    /// The slot homing `v`, allocated if it has none yet. Aggregate
    /// results are preassigned slots before selection, so a use in an
    /// earlier-laid-out block and the def site agree on the location.
    pub fn ensure_slot(&mut self, v: Value, size: u32, align: u32) -> u32 {
        if let Some(ValLoc::Slot(slot)) = self.locs.get(&v) {
            return *slot;
        }
        let slot = self.slot(size, align);
        self.set_slot(v, slot);
        slot
    }

    /// Record a MIR value's debug home without changing where selection
    /// keeps its value. Alloca addresses live in a vreg, but debug
    /// records name the frame slot the address points at.
    pub fn note_slot(&mut self, v: Value, slot: u32) {
        if let Some(entry) = self.f.value_slots.iter_mut().find(|(value, _)| *value == v) {
            entry.1 = slot;
        } else {
            self.f.value_slots.push((v, slot));
        }
    }

    /// Pre-assign a MIR value to a vreg (definitions selected at their
    /// definition site, e.g. alloca addresses in the entry block, where
    /// the definition dominates every use).
    pub fn set_reg(&mut self, v: Value, vr: VReg) {
        self.locs.insert(v, ValLoc::Reg(vr));
    }

    /// Aggregates have no register form, so an aggregate-typed constant
    /// gets a frame slot holding its image, filled once in the entry
    /// block. `mem_of` then resolves it exactly like an alloca, and
    /// `value_vreg` materializes the slot's address on demand.
    pub fn prepare_aggregate_constants(&mut self, mir: &Function) {
        let saved = self.cur;
        self.cur = mir.entry.index() as BlockId;
        // Values nothing resident reads (dead arena entries from
        // scalarizing passes) need no slot and no entry zero-fill.
        let mut used = vec![false; mir.values.len()];
        for block in mir.blocks.iter() {
            for &p in &block.params {
                used[p.index()] = true;
            }
            for &inst in &block.insts {
                mir.insts[inst].kind.for_each_operand(&mut |o| used[o.index()] = true);
            }
            if let Some(term) = &block.term {
                term.for_each_operand(&mut |o| used[o.index()] = true);
            }
        }
        for (v, data) in mir.values.iter_enumerated() {
            if !used[v.index()] {
                continue;
            }
            if is_wide_float(&data.ty) {
                let Def::Const(c) = &data.def else { continue };
                let bits = match c {
                    Const::Float { bits, .. } => *bits,
                    Const::Zero | Const::Null | Const::Undef => 0,
                    other => panic!("glcc native backend: wide-float constant {other:?} in {}", mir.name),
                };
                // The MIR bit pattern is the little-endian memory image
                // for both F80 (80 bits padded to 128) and F128.
                let image = bits.to_le_bytes();
                let slot = self.slot(16, 16);
                for i in 0..2 {
                    let mut chunk = [0u8; 8];
                    chunk.copy_from_slice(&image[i * 8..i * 8 + 8]);
                    let value = if self.isa.big_endian() { i64::from_be_bytes(chunk) } else { i64::from_le_bytes(chunk) };
                    let vr = self.alloc_vreg();
                    self.emit(MInst::new(
                        self.isa.const_move_op(value),
                        Width::W64,
                        smallvec![Operand::Reg(Reg::V(vr)), Operand::Imm(value)],
                    ));
                    self.emit(MInst::new(
                        self.isa.store_op(),
                        Width::W64,
                        smallvec![
                            Operand::Reg(Reg::V(vr)),
                            Operand::Mem(crate::machine::MemOperand {
                                base: Some(Reg::FI(slot)),
                                index: None,
                                scale: 0,
                                disp: (i * 8) as i64,
                                sym: None
                            }),
                        ],
                    ));
                }
                self.wide_const_slots.insert(v, slot);
                continue;
            }
            if !data.ty.is_aggregate() {
                continue;
            }
            let Def::Const(c) = &data.def else { continue };
            let size = data.ty.size_bytes().max(1) as usize;
            let align = glcc_mir::ty::ty_align(&data.ty).max(1);
            let slot = self.slot(size as u32, align as u32);

            let mut image = vec![0u8; size];
            match c {
                Const::Bytes(bytes) => {
                    let n = bytes.len().min(size);
                    image[..n].copy_from_slice(&bytes[..n]);
                    if self.isa.big_endian() {
                        crate::endian::image_to_big(&data.ty, &mut image);
                    }
                }
                // A wide integer constant is a sign-extended scalar
                // pattern in a byte image at the type's own width.
                Const::Int { bits, value } => {
                    let width = ((*bits as usize).div_ceil(8)).min(size);
                    let raw = value.to_le_bytes();
                    if self.isa.big_endian() {
                        for i in 0..width {
                            image[i] = raw[width - 1 - i];
                        }
                    } else {
                        image[..width].copy_from_slice(&raw[..width]);
                    }
                    if *value < 0 && width < size {
                        image[width..].fill(0xff);
                    }
                }
                Const::Zero | Const::Null | Const::Undef => {}
                Const::Float { .. } => {
                    panic!("glcc native backend: float aggregate constant in {}", mir.name)
                }
            }

            let base = crate::machine::MemOperand {
                base: Some(Reg::FI(slot)),
                index: None,
                scale: 0,
                disp: 0,
                sym: None,
            };
            let unit = align.min(8) as usize;
            let mut off = 0usize;
            while off < size {
                let mut span = unit.min(size - off);
                while !span.is_power_of_two() {
                    span -= 1;
                }
                let mut chunk = [0u8; 8];
                chunk[..span].copy_from_slice(&image[off..off + span]);
                let value = if self.isa.big_endian() {
                    // Right-align the span bytes so the big-endian
                    // integer has the same value as the memory image.
                    let mut be = [0u8; 8];
                    be[8 - span..].copy_from_slice(&chunk[..span]);
                    i64::from_be_bytes(be)
                } else {
                    i64::from_le_bytes(chunk)
                };
                let width = match span {
                    8 => Width::W64,
                    4 => Width::W32,
                    2 => Width::W16,
                    _ => Width::W8,
                };
                let vr = self.alloc_vreg();
                self.emit(MInst::new(self.isa.const_move_op(value), width, smallvec![Operand::Reg(Reg::V(vr)), Operand::Imm(value)]));
                self.emit(MInst::new(
                    self.isa.store_op(),
                    width,
                    smallvec![Operand::Reg(Reg::V(vr)), Operand::Mem(crate::machine::MemOperand { disp: off as i64, ..base.clone() })],
                ));
                off += span;
            }
            self.locs.insert(v, ValLoc::Slot(slot));
        }
        self.cur = saved;
    }

    /// Constants rematerialize at every block that needs them in a
    /// register — inside a hot loop that is instructions per
    /// iteration (select arms, store values). Floats have no
    /// immediate form anywhere, so every used F32/F64 constant is
    /// materialized once in the entry block. Integers (whose other
    /// uses fold into immediates and never call this) hoist only the
    /// most-used few. Both capped so a constant-dense function does
    /// not drown the allocator.
    pub fn prepare_float_constants(&mut self, mir: &Function) {
        const MAX_FLOATS: usize = 32;
        const MAX_INTS: usize = 16;
        let saved = self.cur;
        self.cur = mir.entry.index() as BlockId;
        let mut floats = 0usize;
        let mut ints: Vec<Value> = Vec::new();
        for (v, data) in mir.values.iter_enumerated() {
            if !matches!(data.def, Def::Const(_)) || self.use_count(v) == 0 || self.locs.contains_key(&v) {
                continue;
            }
            match &data.ty {
                glcc_mir::Ty::Float(_) if !is_wide_float(&data.ty) => {
                    // Single-use constants rematerialize in their one
                    // block for the same instruction count, without a
                    // function-wide live range (and the spills it forces).
                    if floats < MAX_FLOATS && self.use_count(v) >= 2 {
                        let vr = self.alloc_vreg_class(crate::machine::RegClass::Vec);
                        self.locs.insert(v, ValLoc::Reg(vr));
                        self.materialize_const(mir, v, vr);
                        floats += 1;
                    }
                }
                glcc_mir::Ty::Int { .. } | glcc_mir::Ty::Bool if self.use_count(v) >= 2 => ints.push(v),
                _ => {}
            }
        }
        ints.sort_by_key(|&v| std::cmp::Reverse(self.use_count(v)));
        for v in ints.into_iter().take(MAX_INTS) {
            let vr = self.alloc_vreg();
            self.locs.insert(v, ValLoc::Reg(vr));
            self.materialize_const(mir, v, vr);
        }
        self.cur = saved;
    }

    /// MIR instructions already lowered by fusion (their result is
    /// consumed by the fusing instruction, so the pattern table must
    /// skip them).
    pub fn mark_fused(&mut self, v: Value) {
        self.fused.insert(v);
    }

    pub fn is_fused(&self, v: Value) -> bool {
        self.fused.contains(&v)
    }
}

/// Select a whole MIR function into machine IR.
pub fn select_function(isa: &'static dyn TargetIsa, module: &glcc_mir::Module, func_id: Option<glcc_mir::Func>, mir: &Function, kernel_code_model: bool, pic: bool) -> MFunction {
    let mut sel = FuncSel::new(isa, module, func_id, mir, kernel_code_model, pic);

    // Block parameters: every MIR block param gets a vreg up front, so
    // uses never depend on block walk order. Entry params are excluded:
    // regalloc2 forbids entry liveins, so the ABI moves (emitted by the
    // target's Entry hook) are their only definitions. Landing-pad params
    // are excluded from the machine block's parameter list too: the
    // unwinder delivers them in the payload registers, and the target's
    // BlockStart hook moves them into the preassigned vregs.
    for (b, data) in mir.blocks.iter_enumerated() {
        if b == mir.entry {
            continue;
        }
        for &p in &data.params {
            let vr = sel.alloc_vreg_class(FuncSel::value_class(sel.isa, &mir.values[p].ty));
            if vr.0 == 9 && std::env::var_os("GLCC_RA_DEBUG").is_some() {
                eprintln!("SEL DEBUG: block param {p:?} of block {b:?} -> vreg 9");
            }
            sel.locs.insert(p, ValLoc::Reg(vr));
            if data.lpad.is_none() {
                sel.f.blocks[b.index()].params.push(vr);
            }
        }
    }
    // Instruction results likewise: MIR index order is not dominance
    // order (an exit block can precede the loop body that defines its
    // values), so a use selected before its defining block must map to
    // the same vreg the def will write. Def-site selection overwrites
    // this with a slot for values that live in memory (allocas,
    // aggregates), which simply retires the preassigned vreg.
    // A value nothing in the final IR reads needs no register and, when
    // it is an alloca, no frame slot either. SROA mints one alloca per
    // tracked leaf and later passes drop the unused ones from their
    // blocks; the abandoned arena entries would otherwise each reserve
    // a slot (SQLite's `sqlite3VdbeExec` wastes ~11 KiB that way).
    let mut used = vec![false; mir.values.len()];
    for block in mir.blocks.iter() {
        for &p in &block.params {
            used[p.index()] = true;
        }
        for &inst in &block.insts {
            mir.insts[inst].kind.for_each_operand(&mut |o| used[o.index()] = true);
        }
        if let Some(term) = &block.term {
            term.for_each_operand(&mut |o| used[o.index()] = true);
        }
    }
    for (v, data) in mir.values.iter_enumerated() {
        if let Def::Inst(inst) = data.def {
            if let glcc_mir::InstKind::Alloca { pointee, count } = &mir.insts[inst].kind {
                if !used[v.index()] {
                    continue;
                }
                // An alloca's value is the address of its frame slot.
                // Preassign the slot so a use in a block selected before
                // the defining block still resolves; `value_vreg`
                // materializes the address where it is needed.
                let size = pointee.size_bytes().saturating_mul(*count).clamp(1, u32::MAX as u64) as u32;
                let align = glcc_mir::ty::ty_align(pointee).max(1) as u32;
                let slot = sel.slot(size, align);
                sel.set_slot(v, slot);
                continue;
            }
            if data.ty.is_aggregate() {
                if !used[v.index()] {
                    continue;
                }
                // Aggregate values are addresses of backing storage.
                // Home them now: a use selected before the defining
                // block must already know where the def will write.
                let size = data.ty.size_bytes().next_multiple_of(8).max(1) as u32;
                let align = glcc_mir::ty::ty_align(&data.ty).max(8) as u32;
                let slot = sel.slot(size, align);
                sel.set_slot(v, slot);
            } else {
                let vr = sel.alloc_vreg_class(FuncSel::value_class(sel.isa, &data.ty));
                sel.locs.insert(v, ValLoc::Reg(vr));
            }
        }
    }

    if !mir.naked {
        isa.select_custom(&mut sel, mir, crate::isa::SelItem::Entry);
    }
    // Entry parameters only get a register in the entry hook, so alias
    // their casts to that register afterwards; doing it first would
    // give every `ptrtoint p` its own copy of the incoming argument.
    preassign_aliases(&mut sel, mir);
    if std::env::var_os("GLCC_SELMAP").is_some() {
        for (v, loc) in &sel.locs {
            if let ValLoc::Reg(vr) = loc {
                eprintln!("SELMAP {} value {} -> vreg {}", mir.name, v.index(), vr.0);
            }
        }
    }
    // Only after the entry hook has moved the ABI arguments out of
    // their incoming registers: the slot initialization below is
    // ordinary code and may be allocated to any of them. A naked
    // function is exactly its asm — no compiler-generated entry code
    // may be emitted there.
    if !mir.naked {
        sel.prepare_aggregate_constants(mir);
        sel.prepare_float_constants(mir);
    }
    premark_fused_compares(&mut sel, mir);
    premark_store_ops(&mut sel, mir);
    premark_fabs(&mut sel, mir);

    for (b, data) in mir.blocks.iter_enumerated() {
        sel.cur = b.index() as BlockId;
        sel.block_consts.clear();
        sel.block_slot_addrs.clear();
        isa.block_start(&mut sel, mir, b);
        for &inst in &data.insts {
            // Fused-away instructions (compare folded into a branch)
            // were already lowered by their consumer.
            if mir.insts[inst].result.is_some_and(|r| sel.is_fused(r)) {
                continue;
            }
            sel.cur_loc = mir.insts[inst].loc;
            if isa.select_custom(&mut sel, mir, crate::isa::SelItem::Inst(inst)) {
                continue;
            }
            if try_pattern(&mut sel, mir, isa.patterns(), inst) {
                continue;
            }
            panic!("glcc native backend: cannot select {:?} in function {}", mir.insts[inst].kind, mir.name);
        }
        // Terminators carry no location of their own; attribute the
        // branch and its fused condition to the block's last instruction.
        sel.cur_loc = data.insts.last().and_then(|inst| mir.insts[*inst].loc);
        // A naked function's asm is its whole body; the MIR return is a
        // verifier formality and must not become a `ret` instruction.
        if !mir.naked && !isa.select_custom(&mut sel, mir, crate::isa::SelItem::Term(b)) {
            panic!("glcc native backend: unhandled terminator in block {b:?}");
        }
    }
    sel.f.num_vregs = sel.next_vreg;
    sel.f.vreg_class = std::mem::take(&mut sel.vreg_class);
    split_critical_edges(&mut sel.f);
    prune_dead_blocks(&mut sel.f);
    set_fallthrough(&mut sel.f);
    sel.f
}

/// Record which block physically follows each branch, so encoders can
/// drop the explicit jump for an edge that is already the fallthrough.
pub(crate) fn set_fallthrough(f: &mut MFunction) {
    for bi in 0..f.blocks.len() {
        let next = (bi + 1 < f.blocks.len()).then_some((bi + 1) as BlockId);
        for inst in &mut f.blocks[bi].insts {
            if inst.branch.is_some() {
                inst.fallthrough = next;
            }
        }
    }
}

/// Mark compares that branches and `select`s can re-emit at each use.
///
/// Selection walks a block's instructions before its terminator, so the
/// compare that sets a condition's flags would already have emitted its
/// `setcc`/`cset` by the time the terminator asks to fuse it. Deciding
/// fuseability up front lets the instruction arm skip that definition.
/// A compare is fusable when every use is a branch or `select`
/// condition: the compare is then re-emitted at each use (which also
/// beats materializing it and testing a boolean), so it never needs a
/// value of its own.
fn premark_fused_compares(sel: &mut FuncSel, mir: &Function) {
    let mut cond_uses = std::collections::HashMap::new();
    for block in mir.blocks.iter() {
        for &inst in &block.insts {
            if let InstKind::Select { cond, .. } = mir.insts[inst].kind {
                *cond_uses.entry(cond).or_insert(0usize) += 1;
            }
        }
        if let Some(Terminator::CondBr { cond, .. }) = &block.term {
            *cond_uses.entry(*cond).or_insert(0usize) += 1;
        }
    }
    for (value, uses) in cond_uses {
        if uses != sel.use_count(value) {
            continue;
        }
        // Vector compares are emitted by the vector selector, which
        // has no fused materialization: never mark them fused.
        if matches!(mir.values[value].ty, glcc_mir::Ty::Vector { .. }) {
            continue;
        }
        let Def::Inst(inst) = mir.values[value].def else { continue };
        if matches!(mir.insts[inst].kind, InstKind::Icmp { .. }) {
            sel.mark_fused(value);
        } else if let InstKind::Fcmp { pred, lhs, .. } = mir.insts[inst].kind
            && sel.isa.fuse_fcmp_branch_pred(pred)
            && matches!(mir.values[lhs].ty, glcc_mir::Ty::Float(glcc_mir::FloatKind::F32 | glcc_mir::FloatKind::F64))
        {
            sel.mark_fused(value);
        }
    }
    // A load whose only use is the left operand of a register
    // compare can disappear into the compare's memory operand.
    if sel.isa.fuse_cmp_load_operand() {
        for block in mir.blocks.iter() {
            for &inst in &block.insts {
                if let InstKind::Icmp { pred, .. } = mir.insts[inst].kind {
                    let (_, lhs, rhs) = cmp_operands(mir, inst, pred);
                    let rhs_is_reg = const_int(mir, rhs).is_none_or(|i| !(i32::MIN as i64..=i32::MAX as i64).contains(&i));
                    if rhs_is_reg && sel.use_count(lhs) == 1 && matches!(mir.values[lhs].ty, glcc_mir::Ty::Int { .. } | glcc_mir::Ty::Bool) && matches!(mir.values[lhs].def, Def::Inst(li) if matches!(mir.insts[li].kind, InstKind::Load { .. })) {
                        sel.mark_fused(lhs);
                    }
                }
            }
        }
    }
    // A load whose only use extends it can disappear into the
    // extension's widened load form.
    if sel.isa.fuse_load_into_extend() {
        for block in mir.blocks.iter() {
            for &inst in &block.insts {
                let (src, is_sext) = match mir.insts[inst].kind {
                    InstKind::Zext(s) => (s, false),
                    InstKind::Sext(s) => (s, true),
                    _ => continue,
                };
                if sel.use_count(src) != 1 {
                    continue;
                }
                let Def::Inst(load) = mir.values[src].def else { continue };
                if !matches!(mir.insts[load].kind, InstKind::Load { .. }) {
                    continue;
                }
                let src_bits = scalar_bits_of(mir, src);
                let dst_bits = scalar_bits_of(mir, mir.insts[inst].result.expect("extend has a result"));
                let ok = if is_sext {
                    src_bits <= 16 || (src_bits == 32 && dst_bits == 64)
                } else {
                    src_bits <= 32 && dst_bits >= src_bits
                };
                // Moving the load to the extension point is only
                // sound when nothing between them may write memory.
                let clear_path = mir.blocks.iter().any(|b| {
                    let (Some(lp), Some(ep)) = (b.insts.iter().position(|&i| i == load), b.insts.iter().position(|&i| i == inst)) else {
                        return false;
                    };
                    lp < ep && no_write_between(mir, &b.insts, lp, ep)
                });
                if ok && clear_path && matches!(mir.values[src].ty, glcc_mir::Ty::Int { .. }) {
                    sel.mark_fused(src);
                }
            }
        }
    }
    // An `fcmp` whose only use is a min/max-shaped select can be
    // skipped entirely: the select emits one min/max instruction.
    if sel.isa.fuse_fcmp_minmax() {
        for block in mir.blocks.iter() {
            for &inst in &block.insts {
                if let InstKind::Select { cond, then_val, else_val } = mir.insts[inst].kind
                    && matches!(mir.values[mir.insts[inst].result.expect("select has a result")].ty, glcc_mir::Ty::Float(glcc_mir::FloatKind::F32 | glcc_mir::FloatKind::F64))
                    && sel.use_count(cond) == 1
                    && let Def::Inst(fcmp) = mir.values[cond].def
                    && let InstKind::Fcmp { pred, lhs, rhs } = mir.insts[fcmp].kind
                    && matches!(pred, glcc_mir::FcmpPred::Lt | glcc_mir::FcmpPred::Gt)
                    && ((then_val == lhs && else_val == rhs) || (then_val == rhs && else_val == lhs))
                {
                    sel.mark_fused(cond);
                }
            }
        }
    }
    // A `neg`/`add-one` whose only use is one arm of a select
    // against its own operand fuses into the select.
    if sel.isa.fuse_neg_add_select() {
        let increment_of = |mir: &Function, v: Value| -> Option<Value> {
            let Def::Inst(i) = mir.values[v].def else { return None };
            match mir.insts[i].kind {
                InstKind::Neg(x) => Some(x),
                InstKind::Add(a, b) if const_int(mir, a) == Some(1) => Some(b),
                InstKind::Add(a, b) if const_int(mir, b) == Some(1) => Some(a),
                _ => None,
            }
        };
        for block in mir.blocks.iter() {
            for &inst in &block.insts {
                if let InstKind::Select { then_val, else_val, .. } = mir.insts[inst].kind
                    && matches!(mir.values[mir.insts[inst].result.expect("select has a result")].ty, glcc_mir::Ty::Int { .. })
                {
                    for (arm, other) in [(then_val, else_val), (else_val, then_val)] {
                        if increment_of(mir, arm) == Some(other) && sel.use_count(arm) == 1 {
                            sel.mark_fused(arm);
                        }
                    }
                }
            }
        }
    }
    // Targets that fuse a boolean extension can also skip an `icmp`
    // whose only use extends it, re-emitting the compare there.
    if sel.isa.fuse_icmp_into_extend() {
        for block in mir.blocks.iter() {
            for &inst in &block.insts {
                if let InstKind::Zext(src) | InstKind::Sext(src) = mir.insts[inst].kind
                    && !matches!(mir.values[src].ty, glcc_mir::Ty::Vector { .. })
                    && sel.use_count(src) == 1
                    && let Def::Inst(cmp) = mir.values[src].def
                    && matches!(mir.insts[cmp].kind, InstKind::Icmp { .. })
                {
                    sel.mark_fused(src);
                }
            }
        }
    }
}

/// The binary op of a fused store-op shape (`*p op= v`):
/// `store addr, op(load addr, other)`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum StoreOpKind {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Shl,
    LShr,
    AShr,
}

/// A store whose value is one binary op on a load from the same
/// address (see [`premark_store_ops`]).
pub(crate) struct StoreOpShape {
    pub kind: StoreOpKind,
    /// The load's result value (its definition is skipped).
    pub load: Value,
    /// The binop's result value (its definition is skipped).
    pub binop: Value,
    /// The operand that is not the load.
    pub other: Value,
}

/// The fused shape behind `store`, if there is one. The load, binop
/// and store must sit in one block in that order with nothing that
/// may write memory (or call) in between: the fused form reads and
/// writes the location exactly once, at the store, so an intervening
/// write would change which value the binop sees.
pub(crate) fn store_op_shape(sel: &FuncSel, mir: &Function, store: Inst) -> Option<StoreOpShape> {
    use glcc_mir::InstKind::*;
    let Store { addr, val, flags } = mir.insts[store].kind else { return None };
    if flags.volatile {
        return None;
    }
    match &mir.values[val].ty {
        glcc_mir::Ty::Int { bits } if *bits <= 64 => {}
        glcc_mir::Ty::Ptr { .. } => {}
        _ => return None,
    }
    if sel.use_count(val) != 1 {
        return None;
    }
    let Def::Inst(bop) = mir.values[val].def else { return None };
    let (kind, lhs, rhs) = match mir.insts[bop].kind {
        Add(a, b) => (StoreOpKind::Add, a, b),
        Sub(a, b) => (StoreOpKind::Sub, a, b),
        And(a, b) => (StoreOpKind::And, a, b),
        Or(a, b) => (StoreOpKind::Or, a, b),
        Xor(a, b) => (StoreOpKind::Xor, a, b),
        Shl(a, b) => (StoreOpKind::Shl, a, b),
        LShr(a, b) => (StoreOpKind::LShr, a, b),
        AShr(a, b) => (StoreOpKind::AShr, a, b),
        _ => return None,
    };
    let is_load_of_addr = |v: Value| matches!(mir.values[v].def, Def::Inst(li) if matches!(mir.insts[li].kind, Load { addr: la, .. } if la == addr));
    // The load must be the left operand for the non-commutative ops;
    // either side for the commutative ones.
    let commutative = matches!(kind, StoreOpKind::Add | StoreOpKind::And | StoreOpKind::Or | StoreOpKind::Xor);
    let (load, other) = if is_load_of_addr(lhs) {
        (lhs, rhs)
    } else if commutative && is_load_of_addr(rhs) {
        (rhs, lhs)
    } else {
        return None;
    };
    if sel.use_count(load) != 1 || scalar_bits_of(mir, load) != scalar_bits_of(mir, val) {
        return None;
    }
    let Def::Inst(li) = mir.values[load].def else { return None };
    let Load { flags, .. } = mir.insts[li].kind else { return None };
    if flags.volatile {
        return None;
    }
    // Shifts fuse only in their immediate form.
    if matches!(kind, StoreOpKind::Shl | StoreOpKind::LShr | StoreOpKind::AShr) && const_int(mir, other).is_none() {
        return None;
    }
    for block in mir.blocks.iter() {
        let insts = &block.insts;
        let (Some(lp), Some(bp), Some(sp)) = (
            insts.iter().position(|&i| i == li),
            insts.iter().position(|&i| i == bop),
            insts.iter().position(|&i| i == store),
        ) else {
            continue;
        };
        if !(lp < bp && bp < sp) || !no_write_between(mir, insts, lp, sp) {
            return None;
        }
        return Some(StoreOpShape { kind, load, binop: val, other });
    }
    None
}

/// Whether insts `insts[lo+1..hi]` of one block contain nothing that
/// may write memory (or call): a load at `lo` still sees the same
/// memory at `hi`. Fusion passes that move a load to a later point
/// in the same block require this.
fn no_write_between(mir: &Function, insts: &[Inst], lo: usize, hi: usize) -> bool {
    use glcc_mir::InstKind::*;
    !insts[lo + 1..hi].iter().any(|&i| {
        matches!(
            mir.insts[i].kind,
            Store { .. }
                | AtomicStore { .. }
                | AtomicRmw { .. }
                | AtomicCas { .. }
                | Call { .. }
                | CallExtern { .. }
                | CallIndirect { .. }
                | InlineAsm { .. }
                | Memcpy { .. }
                | Memset { .. }
                | VaStart { .. }
                | VaCopy { .. }
        )
    })
}

/// Mark the load and binop behind every fused store-op shape (see
/// [`store_op_shape`]) so their definitions are skipped; the store
/// hook re-emits the shape as one read-modify-write instruction.
fn premark_store_ops(sel: &mut FuncSel, mir: &Function) {
    if !sel.isa.fuse_store_op() {
        return;
    }
    for block in mir.blocks.iter() {
        for &inst in &block.insts {
            if let Some(shape) = store_op_shape(sel, mir, inst) {
                sel.mark_fused(shape.load);
                sel.mark_fused(shape.binop);
            }
        }
    }
}

/// The `fabs` bitcast chain behind a float-to-float bitcast:
/// `bitcast(float) -> and(raw, signmask) -> xor(raw, set) -> bitcast`.
/// Lowering emits this shape for `fabs`/`__builtin_fabs` (see
/// `float_magnitude` in glcc_lower_mir); the fused form is one masked
/// AND against the pooled abs mask.
pub(crate) struct FabsShape {
    /// The original float value.
    pub orig: Value,
    /// Whether the value is f64 (else f32).
    pub is_f64: bool,
    /// The integer chain values to skip: [raw, set, cleared].
    pub chain: [Value; 3],
}

pub(crate) fn fabs_shape(mir: &Function, bitcast: Inst) -> Option<FabsShape> {
    use glcc_mir::InstKind::*;
    let Bitcast(cleared) = mir.insts[bitcast].kind else { return None };
    let res = mir.insts[bitcast].result?;
    let is_f64 = match &mir.values[res].ty {
        glcc_mir::Ty::Float(glcc_mir::FloatKind::F64) => true,
        glcc_mir::Ty::Float(glcc_mir::FloatKind::F32) => false,
        _ => return None,
    };
    let bits: u32 = if is_f64 { 64 } else { 32 };
    let sign_bit = |v: Value| -> bool {
        if let Some(c) = const_int(mir, v) {
            // Constants may be sign-extended to i64; mask to width.
            let masked = if bits == 64 { c as u64 } else { (c as u64) & ((1u64 << bits) - 1) };
            return masked == (1u64 << (bits - 1));
        }
        // Unoptimized MIR keeps the shift: `1 << (bits-1)`.
        matches!(mir.values[v].def, Def::Inst(si) if matches!(mir.insts[si].kind, Shl(one, top) if const_int(mir, one) == Some(1) && const_int(mir, top) == Some((bits - 1) as i64)))
    };
    let Def::Inst(xi) = mir.values[cleared].def else { return None };
    let Xor(a, b) = mir.insts[xi].kind else { return None };
    // One xor operand is `raw`, the other is `and(raw, signmask)`.
    let split = |raw_c: Value, set_c: Value| -> Option<(Value, Value, Value)> {
        let Def::Inst(ai) = mir.values[set_c].def else { return None };
        let And(x, y) = mir.insts[ai].kind else { return None };
        if x == raw_c && sign_bit(y) {
            Some((raw_c, set_c, cleared))
        } else if y == raw_c && sign_bit(x) {
            Some((raw_c, set_c, cleared))
        } else {
            None
        }
    };
    let (raw, set, _) = split(a, b).or_else(|| split(b, a))?;
    let Def::Inst(bi) = mir.values[raw].def else { return None };
    let Bitcast(orig) = mir.insts[bi].kind else { return None };
    let orig_is_f64 = match &mir.values[orig].ty {
        glcc_mir::Ty::Float(glcc_mir::FloatKind::F64) => true,
        glcc_mir::Ty::Float(glcc_mir::FloatKind::F32) => false,
        _ => return None,
    };
    if orig_is_f64 != is_f64 {
        return None;
    }
    Some(FabsShape { orig, is_f64, chain: [raw, set, cleared] })
}

/// Mark the integer chain behind every `fabs`-shaped bitcast (see
/// [`fabs_shape`]) so its definitions are skipped; the bitcast hook
/// re-emits the shape as one masked AND.
fn premark_fabs(sel: &mut FuncSel, mir: &Function) {
    if !sel.isa.fuse_fabs() {
        return;
    }
    for block in mir.blocks.iter() {
        for &inst in &block.insts {
            if let Some(shape) = fabs_shape(mir, inst)
                && sel.use_count(shape.chain[0]) == 2
                && sel.use_count(shape.chain[1]) == 1
                && sel.use_count(shape.chain[2]) == 1
            {
                for v in shape.chain {
                    sel.mark_fused(v);
                }
            }
        }
    }
}

/// Same-width integer/pointer casts (`bitcast`, `ptrtoint`, `inttoptr`)
/// are identities on the machine level. Give the result the source
/// value's virtual register up front, so uses selected before the cast
/// still see one definition and selection can emit nothing for it.
fn preassign_aliases(sel: &mut FuncSel, mir: &Function) {
    for (v, _) in mir.values.iter_enumerated() {
        let mut cur = v;
        while let Some(src) = alias_source(mir, cur) {
            cur = src;
        }
        if cur == v {
            continue;
        }
        if let Some(ValLoc::Reg(vr)) = sel.locs.get(&cur) {
            sel.locs.insert(v, ValLoc::Reg(*vr));
        }
    }
}

fn alias_source(mir: &Function, v: Value) -> Option<Value> {
    let Def::Inst(inst) = mir.values[v].def else { return None };
    let src = match mir.insts[inst].kind {
        InstKind::Bitcast(src) | InstKind::PtrToInt(src) | InstKind::IntToPtr(src) => src,
        _ => return None,
    };
    let dst_ty = &mir.values[v].ty;
    let src_ty = &mir.values[src].ty;
    if matches!(dst_ty, glcc_mir::Ty::Float(_)) || matches!(src_ty, glcc_mir::Ty::Float(_)) {
        return None;
    }
    (scalar_bits(dst_ty) == scalar_bits(src_ty) && scalar_bits(dst_ty) > 0).then_some(src)
}

/// Drop blocks unreachable from the entry. The register allocator only
/// walks reachable blocks, so dead blocks would break its liveness
/// invariants; MIR routinely contains them (arms of `if` that both
/// return leave the join unreachable).
fn prune_dead_blocks(f: &mut MFunction) {
    let mut order: Vec<BlockId> = Vec::with_capacity(f.blocks.len());
    let mut remap = vec![u32::MAX; f.blocks.len()];
    let mut stack = vec![0u32];
    remap[0] = 0;
    while let Some(b) = stack.pop() {
        order.push(b);
        for &succ in f.blocks[b as usize].succs.iter().chain(&f.blocks[b as usize].unwind_succs) {
            if remap[succ as usize] == u32::MAX {
                remap[succ as usize] = 0;
                stack.push(succ);
            }
        }
    }
    for (new, &old) in order.iter().enumerate() {
        remap[old as usize] = new as BlockId;
    }
    if order.len() == f.blocks.len() {
        return;
    }
    let mut blocks = std::mem::take(&mut f.blocks);
    for &old in &order {
        let b = &mut blocks[old as usize];
        for s in b.succs.iter_mut().chain(b.unwind_succs.iter_mut()) {
            *s = remap[*s as usize];
        }
        for inst in b.insts.iter_mut() {
            if let Some(br) = &mut inst.branch {
                for t in br.targets.iter_mut() {
                    *t = remap[*t as usize];
                }
            }
            if let Some(target) = &mut inst.eh_unwind {
                *target = remap[*target as usize];
            }
            if let Some(table) = &mut inst.jump_table {
                for t in table.entries.iter_mut() {
                    *t = remap[*t as usize];
                }
            }
        }
    }
    f.blocks = order.iter().map(|old| std::mem::take(&mut blocks[*old as usize])).collect();
}

fn try_pattern(sel: &mut FuncSel, mir: &Function, table: &PatternTable, inst: Inst) -> bool {
    let data = &mir.insts[inst];
    let mut operands: SmallVec<[Value; 4]> = SmallVec::new();
    data.kind.for_each_operand(&mut |v| operands.push(v));

    for p in table.patterns {
        // Match on the variant only: payload fields (dummy values in
        // the table rows) are predicates' business, not the key's.
        if std::mem::discriminant(&p.kind) != std::mem::discriminant(&data.kind) {
            continue;
        }
        if let Some(max) = p.res_max {
            let Some(res) = data.result else { continue };
            let bits = scalar_bits(&mir.values[res].ty);
            if bits == 0 || bits > max {
                continue;
            }
        }
        if !shape_matches(mir, operands.first().copied(), &p.lhs) || !shape_matches(mir, operands.get(1).copied(), &p.rhs) {
            continue;
        }
        for e in &p.emit {
            let width = match e.width {
                EmitWidth::Result => {
                    let res = data.result.expect("pattern emitting Result width without a result");
                    value_width(&mir.values[res].ty)
                }
                EmitWidth::OfOpnd(n) => value_width(&mir.values[operands[n as usize]].ty),
                EmitWidth::Fixed(w) => w,
            };
            let slots: SmallVec<[Operand; 4]> = e
                .slots
                .iter()
                .map(|s| match s {
                    SlotSel::Result => {
                        let res = data.result.expect("pattern emitting Result slot without a result");
                        Operand::Reg(Reg::V(sel.value_vreg(mir, res)))
                    }
                    SlotSel::Opnd(i) => Operand::Reg(Reg::V(sel.value_vreg(mir, operands[*i as usize]))),
                    SlotSel::OpndImm(i) => {
                        let v = operands[*i as usize];
                        let value = match &mir.values[v].def {
                            Def::Const(Const::Int { value, .. }) => i64::try_from(*value).unwrap_or_else(|_| panic!("glcc native backend: 65+-bit immediate not yet supported")),
                            Def::Const(Const::Null) => 0,
                            d => panic!("glcc native backend: OpndImm on non-constant {d:?}"),
                        };
                        Operand::Imm(value)
                    }
                    SlotSel::Imm(v) => Operand::Imm(*v),
                    SlotSel::MemOf(i) => Operand::Mem(sel.mem_of(mir, operands[*i as usize])),
                })
                .collect();
            sel.emit(MInst::new(e.op, width, slots));
        }
        return true;
    }
    false
}

fn shape_matches(mir: &Function, v: Option<Value>, shape: &Shape) -> bool {
    let Some(v) = v else { return matches!(shape, Shape::Any) };
    let is_const = matches!(mir.values[v].def, Def::Const(_));
    let value = match &mir.values[v].def {
        Def::Const(Const::Int { value, .. }) => Some(*value),
        Def::Const(Const::Null) => Some(0),
        _ => None,
    };
    match shape {
        Shape::Any => true,
        Shape::ConstIn(lo, hi) => value.is_some_and(|c| c >= i128::from(*lo) && c <= i128::from(*hi)),
        Shape::ConstIs(c) => value == Some(i128::from(*c)),
        Shape::NonConst => !is_const,
    }
}

/// Bits of a scalar integer/pointer/bool type, 0 for anything else.
/// F80/F128 report their full 16-byte register width; `value_width`
/// deliberately maps them to `W64` because no x86 width class is 128
/// bits — callers that move or address one check `is_wide_float`.
pub fn scalar_bits(ty: &glcc_mir::Ty) -> u32 {
    match ty {
        glcc_mir::Ty::Int { bits } | glcc_mir::Ty::Ptr { bits, .. } => *bits,
        glcc_mir::Ty::Bool => 8,
        glcc_mir::Ty::Float(glcc_mir::FloatKind::F32) => 32,
        glcc_mir::Ty::Float(glcc_mir::FloatKind::F64) => 64,
        glcc_mir::Ty::Float(glcc_mir::FloatKind::F80 | glcc_mir::FloatKind::F128) => 128,
        _ => 0,
    }
}

/// F80 (`long double` on x86-64) and F128 (`__float128`) are held whole
/// in one 16-byte vector register.
pub fn is_wide_float(ty: &glcc_mir::Ty) -> bool {
    matches!(ty, glcc_mir::Ty::Float(glcc_mir::FloatKind::F80 | glcc_mir::FloatKind::F128))
}

pub fn value_width(ty: &glcc_mir::Ty) -> crate::machine::Width {
    // Aggregates are addressed through 64-bit limbs; a wide integer
    // reaching selection has no arithmetic left (legalization split
    // it), only inserts, extracts, and copies.
    if ty.is_aggregate() {
        return crate::machine::Width::W64;
    }
    if is_wide_float(ty) {
        return crate::machine::Width::W64;
    }
    // A vector fills one xmm register. The machine Width enum stops at
    // 64 bits, so vector moves and arithmetic use the 32-bit carrier
    // form (no operand-size or REX.W prefix); the SSE opcode itself
    // selects the 128-bit operation.
    if matches!(ty, glcc_mir::Ty::Vector { .. }) {
        return crate::machine::Width::W32;
    }
    match scalar_bits(ty) {
        b if (1..=8).contains(&b) => crate::machine::Width::W8,
        b if (9..=16).contains(&b) => crate::machine::Width::W16,
        b if (17..=32).contains(&b) => crate::machine::Width::W32,
        b if (33..=64).contains(&b) => crate::machine::Width::W64,
        b => panic!("glcc native backend: unsupported scalar width {b} for type {:?}", ty),
    }
}

/// The result register of `inst`, materializing it if needed.
pub fn result_vreg(sel: &mut FuncSel, mir: &Function, inst: Inst) -> VReg {
    sel.value_vreg(mir, mir.insts[inst].result.expect("instruction has a result"))
}

/// Destination for a result-producing arm: the preassigned register, or
/// a fresh temp when the result is slot-homed (aggregates), paired with
/// the slot `store_result` writes the temp into afterwards. Defining
/// the instruction into `result_vreg`'s slot-address register instead
/// would define that vreg twice.
pub fn result_dest(sel: &mut FuncSel, mir: &Function, inst: Inst) -> (VReg, Option<u32>) {
    let res = mir.insts[inst].result.expect("instruction has a result");
    match sel.value_loc(mir, res) {
        ValLoc::Slot(slot) => (sel.alloc_vreg_class(FuncSel::value_class(sel.isa, &mir.values[res].ty)), Some(slot)),
        ValLoc::Reg(vr) => (vr, None),
    }
}

/// Write `v` into the slot `result_dest` returned (no-op for register
/// results) at `width`.
pub fn store_result(sel: &mut FuncSel, slot: Option<u32>, v: VReg, width: Width) {
    let Some(slot) = slot else { return };
    sel.emit(MInst::new(
        sel.isa.store_op(),
        width,
        smallvec![
            Operand::Reg(Reg::V(v)),
            Operand::Mem(crate::machine::MemOperand {
                base: Some(Reg::FI(slot)),
                index: None,
                scale: 0,
                disp: 0,
                sym: None
            })
        ],
    ));
}

/// Width of the result type of `inst`.
pub fn result_width(mir: &Function, inst: Inst) -> crate::machine::Width {
    let result = mir.insts[inst].result.expect("instruction has a result");
    if mir.values[result].ty.is_aggregate() {
        return crate::machine::Width::W64;
    }
    value_width(&mir.values[result].ty)
}

/// The first (often only) MIR operand of `inst`.
pub fn single_value(mir: &Function, inst: Inst) -> Value {
    let mut operands: Vec<Value> = Vec::new();
    mir.insts[inst].kind.for_each_operand(&mut |v| operands.push(v));
    operands[0]
}

/// The register holding `inst`'s first operand.
pub fn single_operand(sel: &mut FuncSel, mir: &Function, inst: Inst) -> VReg {
    sel.value_vreg(mir, single_value(mir, inst))
}

/// Bits of a value's scalar type.
pub fn scalar_bits_of(mir: &Function, v: Value) -> u32 {
    scalar_bits(&mir.values[v].ty)
}

pub fn is_const(mir: &Function, v: Value) -> bool {
    matches!(mir.values[v].def, Def::Const(_))
}

/// Integer value of a constant operand, for immediate forms. Pointers
/// and integers both use `Const::Int`; `Null`/`Undef` read as zero.
pub fn const_int(mir: &Function, v: Value) -> Option<i64> {
    match &mir.values[v].def {
        Def::Const(Const::Int { value, .. }) => i64::try_from(*value).ok(),
        Def::Const(Const::Null | Const::Undef) => Some(0),
        _ => None,
    }
}

pub fn is_f64(mir: &Function, v: Value) -> bool {
    matches!(mir.values[v].ty, glcc_mir::Ty::Float(glcc_mir::FloatKind::F64))
}

/// Mirror a compare predicate for `cmp b, a`.
pub fn swap_pred(pred: glcc_mir::IcmpPred) -> glcc_mir::IcmpPred {
    use glcc_mir::IcmpPred::*;
    match pred {
        Eq => Eq,
        Ne => Ne,
        Ult => Ugt,
        Ule => Uge,
        Ugt => Ult,
        Uge => Ule,
        Slt => Sgt,
        Sle => Sge,
        Sgt => Slt,
        Sge => Sle,
    }
}

/// Operands of an `Icmp` as `(predicate, left, right)`, with a constant
/// left operand swapped to the right so `pred` describes `left - right`.
pub fn cmp_operands(mir: &Function, inst: Inst, pred: glcc_mir::IcmpPred) -> (glcc_mir::IcmpPred, Value, Value) {
    let InstKind::Icmp { lhs, rhs, .. } = mir.insts[inst].kind else { unreachable!() };
    if is_const(mir, lhs) && !is_const(mir, rhs) {
        (swap_pred(pred), rhs, lhs)
    } else {
        (pred, lhs, rhs)
    }
}

/// A case value as the bit pattern the scrutinee's width compares.
pub fn case_bits(value: i128, width: Width) -> u64 {
    match width {
        Width::W8 => value as u8 as u64,
        Width::W16 => value as u16 as u64,
        Width::W32 => value as u32 as u64,
        Width::W64 | Width::W128 => value as u64,
    }
}

/// Byte stride of one GEP step through `ty`: array indexing steps by the
/// element size; a scalar step is pointer arithmetic over a single
/// element, sized by the pointee itself.
pub fn step_size(ty: &glcc_mir::Ty) -> u64 {
    match ty {
        glcc_mir::Ty::Array { elem, .. } => elem.size_bytes(),
        t => t.size_bytes(),
    }
}

/// Fold a GEP's constant steps into a displacement and collect its
/// dynamic terms as `(index, byte stride)`.
pub fn gep_layout(mir: &Function, base: Value, indices: &[glcc_mir::GepIndex]) -> (i64, Vec<(Value, u64)>) {
    let mut ty = match &mir.values[base].ty {
        glcc_mir::Ty::Ptr { pointee, .. } => (**pointee).clone(),
        t => panic!("glcc native backend: GEP through {t:?}"),
    };
    let mut disp: i64 = 0;
    let mut dyn_terms: Vec<(Value, u64)> = Vec::new();
    for idx in indices {
        let step = glcc_mir::Signature::gep_step(&ty, idx).unwrap_or_else(|| panic!("glcc native backend: bad GEP step"));
        match idx {
            glcc_mir::GepIndex::Field(i) => {
                let glcc_mir::Ty::Struct { offsets, .. } = &ty else {
                    panic!("glcc native backend: Field step through {ty:?}")
                };
                disp += offsets[*i as usize] as i64;
            }
            glcc_mir::GepIndex::ConstIndex(c) => disp += *c as i64 * step_size(&ty) as i64,
            glcc_mir::GepIndex::Index(v) => dyn_terms.push((*v, step_size(&ty))),
        }
        ty = step;
    }
    (disp, dyn_terms)
}

/// regalloc2 requires critical edges (multi-way branch into a block
/// with several predecessors) to be split: insert a forwarding block
/// per edge. Targets' branch emission never sees these; they only
/// forward block params.
fn split_critical_edges(f: &mut MFunction) {
    let npreds: Vec<usize> = {
        let mut p = vec![0usize; f.blocks.len()];
        for b in &f.blocks {
            for &s in b.succs.iter().chain(&b.unwind_succs) {
                p[s as usize] += 1;
            }
        }
        p
    };
    let original = f.blocks.len();
    for bi in 0..original {
        // Unwind edges count as successors for the allocator's
        // critical-edge rule even though no branch names them.
        if f.blocks[bi].succs.len() + f.blocks[bi].unwind_succs.len() <= 1 {
            continue;
        }
        for edge in 0..f.blocks[bi].succs.len() {
            let succ = f.blocks[bi].succs[edge];
            if npreds[succ as usize] <= 1 {
                continue;
            }
            // Thread the edge's original argument vregs through the
            // forwarding block unchanged: they are defined in bi and
            // feed succ's block params. Fresh vregs here would have no
            // definition at all (the split edge would carry them into
            // their own defining block), and regalloc2 then reports
            // them as live-in to the entry.
            let args = f.blocks[bi]
                .insts
                .last()
                .and_then(|i| i.branch.as_ref())
                .map(|br| br.args[edge].clone())
                .unwrap_or_default();
            let new: BlockId = f.blocks.len() as u32;
            let mut jmp = MInst::new(OpId::JMP, crate::machine::Width::W64, smallvec![]);
            jmp.branch = Some(crate::machine::BranchInfo {
                targets: smallvec![succ],
                args: vec![args],
            });
            f.blocks.push(MBlock {
                params: Vec::new(),
                insts: vec![jmp],
                succs: smallvec![succ],
                unwind_succs: SmallVec::new(),
                eh_filters: SmallVec::new(),
            });
            let last = f.blocks[bi].insts.last_mut().expect("multi-succ block ends in a branch");
            let br = last.branch.as_mut().expect("multi-succ block ends in a branch");
            br.targets[edge] = new;
            // The forwarding block has no params: the original args
            // move to its jump.
            br.args[edge] = smallvec::smallvec![];
            // A jump table entry is a real edge too: it must enter via
            // the forwarding block so the allocator's edge moves (spill
            // reloads) run on that path.
            if let Some(table) = &mut last.jump_table {
                for target in &mut table.entries {
                    if *target == succ {
                        *target = new;
                    }
                }
            }
            f.blocks[bi].succs[edge] = new;
        }
    }
}
