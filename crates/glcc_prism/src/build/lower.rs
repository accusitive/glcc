//! MIR value and operation lowering: value shapes, loads, and ALU
//! forms.
//!
//! MIR values become registers, inline sources (interface reads and
//! constants), or flattened aggregates; operations become the single
//! lane-wise [`Alu`] set, with widths taken from the result type and
//! float-vs-integer from the operand types.

use std::collections::HashMap;
use std::format;
use std::vec::Vec;

use smallvec::{SmallVec, smallvec};

use glcc_mir::GepIndex;
use glcc_mir::ir::{Const, Def, Global, Inst, InstKind, Value};

use super::FnBuilder;
use super::helpers::{agg_leaf_count, fcmp_code, icmp_code, mir_reg_ty};
use crate::ir::{Alu, Body, Lod, Op, RegTy, Src, Stmt, Swizzle, Tex, VReg};

/// One MIR value's PrismIR shape: a register, an inline interface
/// source (inputs and uniforms read directly as operands), a
/// flattened aggregate of leaves, or an undefined value.
#[derive(Debug, Clone)]
pub(super) enum PVal {
    V(VReg),
    Src(Src),
    Agg(Vec<PVal>),
    Undef,
    /// A global's address: samplers resolve through it at the sample;
    /// uniforms through loads. Any other use is a lowering bug.
    Global(Global),
}

impl FnBuilder<'_> {
    /// Materialize a value shape into a register (a `mov` when it is
    /// an inline source or an undefined leaf), emitting into `body`.
    pub(super) fn materialize(&mut self, val: &PVal, ty: RegTy, body: &mut Body) -> Result<VReg, String> {
        match val {
            PVal::V(v) => Ok(*v),
            PVal::Undef => {
                let dst = self.push_reg(ty);
                body.stmts.push(Stmt::Op(Op {
                    dst,
                    kind: Alu::Mov,
                    srcs: smallvec![Src::Undef],
                }));
                Ok(dst)
            }
            PVal::Src(src) => {
                let dst = self.push_reg(ty);
                body.stmts.push(Stmt::Op(Op {
                    dst,
                    kind: Alu::Mov,
                    srcs: smallvec![src.clone()],
                }));
                Ok(dst)
            }
            PVal::Global(global) => Err(format!("prism: global '{}' used as a value (materialize)", self.global_name(*global))),
            PVal::Agg(_) => Err("prism: an aggregate flowed where a value is required".to_string()),
        }
    }

    /// Flatten a value shape into the register list a leaf position
    /// sequence needs (interface outputs, exit values).
    pub(super) fn flatten_regs(&mut self, val: &PVal, tys: &[RegTy], body: &mut Body) -> Result<SmallVec<[VReg; 8]>, String> {
        let mut out = SmallVec::new();
        match val {
            PVal::Agg(leaves) => {
                for (index, leaf) in leaves.iter().enumerate() {
                    let ty = *tys.get(index).ok_or("prism: aggregate shape mismatch")?;
                    match leaf {
                        PVal::Agg(_) => return Err("prism: nested aggregate where a leaf is required".to_string()),
                        flat => out.push(self.materialize(flat, ty, body)?),
                    }
                }
            }
            flat => {
                let ty = *tys.first().ok_or("prism: aggregate shape mismatch")?;
                out.push(self.materialize(flat, ty, body)?);
            }
        }
        Ok(out)
    }
    /// The value shape of a MIR value: the environment first, then
    /// constants and globals from the value's own definition (branch
    /// and loop edges carry constant arguments).
    pub(super) fn pval_of(&self, v: Value, env: &HashMap<Value, PVal>) -> Result<PVal, String> {
        if let Some(pval) = env.get(&v) {
            return Ok(pval.clone());
        }
        match &self.func.values[v].def {
            Def::Const(Const::Int { value, .. }) => Ok(PVal::Src(Src::ConstI32(*value as i32))),
            Def::Const(Const::Float {
                kind: glcc_mir::ty::FloatKind::F32,
                bits,
            }) => Ok(PVal::Src(Src::ConstF32(f32::from_bits(*bits as u32)))),
            Def::Const(Const::Zero) => Ok(PVal::Src(Src::ConstF32(0.0))),
            Def::Const(Const::Undef) => Ok(PVal::Undef),
            Def::Const(_) => Err("prism: unsupported constant on an edge".to_string()),
            Def::Inst(id) => match &self.func.insts[*id].kind {
                InstKind::GlobalAddr { global } => Ok(PVal::Global(*global)),
                _ => Err("prism: operand defined outside the reachable region".to_string()),
            },
            _ => Err("prism: operand defined outside the reachable region".to_string()),
        }
    }

    /// One source operand for a MIR value.
    pub(super) fn src_of(&self, v: Value, env: &HashMap<Value, PVal>) -> Result<Src, String> {
        if let Some(pval) = env.get(&v) {
            return match pval {
                PVal::V(reg) => Ok(Src::VReg {
                    v: *reg,
                    swizzle: None,
                    negate: false,
                }),
                PVal::Src(src) => Ok(src.clone()),
                PVal::Undef => Ok(Src::Undef),
                PVal::Agg(_) => Err("prism: an aggregate flowed into an operand".to_string()),
                PVal::Global(global) => Err(format!("prism: global '{}' used as a value", self.global_name(*global))),
            };
        }
        // Constants read inline.
        match &self.func.values[v].def {
            Def::Const(Const::Int { value, .. }) => Ok(Src::ConstI32(*value as i32)),
            Def::Const(Const::Float {
                kind: glcc_mir::ty::FloatKind::F32,
                bits,
            }) => Ok(Src::ConstF32(f32::from_bits(*bits as u32))),
            Def::Const(Const::Zero) => Ok(Src::ConstF32(0.0)),
            _ => Err("prism: operand defined outside the reachable region".to_string()),
        }
    }
    pub(super) fn lower_inst(&mut self, inst: Inst, env: &mut HashMap<Value, PVal>, body: &mut Body) -> Result<(), String> {
        let data = self.func.insts[inst].clone();
        let Some(result) = data.result else {
            return Ok(());
        };
        let kind = data.kind;
        let pval = match &kind {
            InstKind::ExtractValue { agg, index } => {
                let base = self.pval_of(*agg, env)?;
                match base {
                    PVal::Agg(leaves) => leaves.get(*index as usize).cloned().ok_or("prism: aggregate leaf out of range")?,
                    PVal::Undef => PVal::Undef,
                    _ => return Err("prism: extract from a non-aggregate".to_string()),
                }
            }
            InstKind::InsertValue { agg, elem, index } => {
                let base = match env.get(agg).cloned() {
                    Some(base) => base,
                    None => {
                        let leaves = agg_leaf_count(&self.func.values[*agg].ty);
                        PVal::Agg(vec![PVal::Undef; leaves])
                    }
                };
                let PVal::Agg(mut leaves) = base else {
                    return Err("prism: insert into a non-aggregate".to_string());
                };
                let elem_val = self.pval_of(*elem, env)?;
                let slot = leaves.get_mut(*index as usize).ok_or("prism: aggregate leaf out of range")?;
                *slot = elem_val;
                PVal::Agg(leaves)
            }
            InstKind::ExtractLane { vec, lane } => {
                let src = self.src_of(*vec, env)?;
                PVal::Src(reswizzle(src, Some(Swizzle::from_slice(&[*lane])), false))
            }
            InstKind::Load { addr, .. } => self.lower_load(*addr, env)?,
            InstKind::GlobalAddr { global } => PVal::Global(*global),
            InstKind::SampleImage { image, coord } => {
                let sampler = self.sampler_of(*image, env)?;
                let coord = self.src_of(*coord, env)?;
                let dst = self.push_reg(mir_reg_ty(&self.func.values[result].ty));
                body.stmts.push(Stmt::Tex(Tex {
                    dst,
                    sampler,
                    coord,
                    lod: Lod::Implicit,
                }));
                PVal::V(dst)
            }
            _ => {
                let dst = self.lower_alu(&kind, result, env, body)?;
                PVal::V(dst)
            }
        };
        env.insert(result, pval);
        Ok(())
    }

    /// Loads read uniforms as interface sources. A whole-object load
    /// of a multi-leaf uniform flattens into its leaf sources; geps
    /// with constant steps pick the leaf at that path; a single
    /// dynamic step indexes a vector-element array relatively.
    fn lower_load(&mut self, addr: Value, env: &mut HashMap<Value, PVal>) -> Result<PVal, String> {
        let (global, path, dynamic) = self.resolve_uniform_addr(addr)?;
        let name = self.global_name(global);
        let Some(object) = self.interface.uniform_by_name(&name) else {
            return Err(format!("prism: load from '{name}', which is not a uniform"));
        };
        if let Some(index) = dynamic {
            let base_leaf = self.interface.uniform_leaf(object, &path).ok_or("prism: dynamic uniform index into a non-array")?;
            if base_leaf.ty.lanes() == 1 {
                return Err("prism: dynamic indexing of scalar uniform arrays is not supported".to_string());
            }
            let index_src = self.src_of(index, env)?;
            let index_reg = index_src.vreg().ok_or("prism: dynamic uniform index must be a register")?;
            return Ok(PVal::Src(Src::Uniform {
                object,
                reg: base_leaf.creg,
                swizzle: None,
                negate: false,
                rel: Some(index_reg),
            }));
        }
        let uniform = &self.interface.uniforms[object as usize];
        let src_for = |leaf: &crate::interface::UniformLeaf| Src::Uniform {
            object,
            reg: leaf.creg,
            swizzle: (leaf.lane > 0).then(|| Swizzle::from_slice(&[leaf.lane])),
            negate: false,
            rel: None,
        };
        if let Some(leaf) = self.interface.uniform_leaf(object, &path) {
            return Ok(PVal::Src(src_for(leaf)));
        }
        // A partial path (a whole sub-object): flatten its leaves.
        let leaves: Vec<PVal> = uniform
            .leaves
            .iter()
            .filter(|leaf| leaf.path.starts_with(&path))
            .map(|leaf| PVal::Src(src_for(leaf)))
            .collect();
        if leaves.is_empty() {
            return Err(format!("prism: uniform '{name}' member not found"));
        }
        Ok(PVal::Agg(leaves))
    }

    /// Resolve a load address to a uniform global, a constant member
    /// path, and an optional dynamic array index.
    fn resolve_uniform_addr(&self, addr: Value) -> Result<(Global, Vec<u32>, Option<Value>), String> {
        let mut path: Vec<u32> = Vec::new();
        let mut dynamic: Option<Value> = None;
        let mut current = addr;
        loop {
            match &self.func.values[current].def {
                Def::Inst(id) => match &self.func.insts[*id].kind {
                    InstKind::GlobalAddr { global } => return Ok((*global, path, dynamic)),
                    InstKind::GetElementPtr { base, indices } => {
                        for index in indices.iter().rev() {
                            match *index {
                                GepIndex::Field(i) => path.insert(0, i),
                                GepIndex::ConstIndex(i) => path.insert(0, i as u32),
                                GepIndex::Index(v) => {
                                    if dynamic.is_some() {
                                        return Err("prism: multi-dimensional dynamic uniform indexing is not supported".to_string());
                                    }
                                    dynamic = Some(v);
                                    path.push(0);
                                }
                            }
                        }
                        current = *base;
                    }
                    _ => return Err("prism: load from a non-global address".to_string()),
                },
                _ => return Err("prism: load from a non-global address".to_string()),
            }
        }
    }

    fn global_name(&self, global: Global) -> String {
        self.module.globals[global].name.clone()
    }

    fn sampler_of(&self, image: Value, env: &HashMap<Value, PVal>) -> Result<u32, String> {
        let global = match env.get(&image) {
            Some(PVal::Global(global)) => *global,
            _ => match &self.func.values[image].def {
                Def::Inst(id) => match &self.func.insts[*id].kind {
                    InstKind::GlobalAddr { global } => *global,
                    _ => return Err("prism: sample from a non-global image".to_string()),
                },
                _ => return Err("prism: sample from a non-global image".to_string()),
            },
        };
        let name = self.global_name(global);
        self.interface
            .sampler_by_name(&name)
            .ok_or_else(|| format!("prism: sample from '{name}', which is not a declared sampler"))
    }

    /// The operation forms. `result` carries the MIR result type.
    fn lower_alu(&mut self, kind: &InstKind, result: Value, env: &mut HashMap<Value, PVal>, body: &mut Body) -> Result<VReg, String> {
        let ty = mir_reg_ty(&self.func.values[result].ty);
        match kind {
            InstKind::Add(a, b) | InstKind::FAdd(a, b) => {
                let (a, b) = self.two(*a, *b, env)?;
                Ok(self.emit_op(ty, Alu::Add, smallvec![a, b], body))
            }
            InstKind::Sub(a, b) | InstKind::FSub(a, b) => {
                let (a, b) = self.two(*a, *b, env)?;
                Ok(self.emit_op(ty, Alu::Sub, smallvec![a, b], body))
            }
            InstKind::Mul(a, b) | InstKind::FMul(a, b) => {
                let (a, b) = self.two(*a, *b, env)?;
                Ok(self.emit_op(ty, Alu::Mul, smallvec![a, b], body))
            }
            InstKind::FDiv(a, b) => {
                // Era ISAs have no divide: reciprocal, then multiply.
                let b_src = self.src_of(*b, env)?;
                let rcp = self.push_reg(ty);
                body.stmts.push(Stmt::Op(Op {
                    dst: rcp,
                    kind: Alu::Rcp,
                    srcs: smallvec![b_src],
                }));
                let a_src = self.src_of(*a, env)?;
                let rcp_src = Src::VReg {
                    v: rcp,
                    swizzle: None,
                    negate: false,
                };
                Ok(self.emit_op(ty, Alu::Mul, smallvec![a_src, rcp_src], body))
            }
            InstKind::Sdiv(a, b) => {
                let (a, b) = self.two(*a, *b, env)?;
                Ok(self.emit_op(ty, Alu::IDiv { unsigned: false }, smallvec![a, b], body))
            }
            InstKind::Udiv(a, b) => {
                let (a, b) = self.two(*a, *b, env)?;
                Ok(self.emit_op(ty, Alu::IDiv { unsigned: true }, smallvec![a, b], body))
            }
            InstKind::Srem(a, b) => {
                let (a, b) = self.two(*a, *b, env)?;
                Ok(self.emit_op(ty, Alu::IRem { unsigned: false }, smallvec![a, b], body))
            }
            InstKind::Urem(a, b) => {
                let (a, b) = self.two(*a, *b, env)?;
                Ok(self.emit_op(ty, Alu::IRem { unsigned: true }, smallvec![a, b], body))
            }
            InstKind::And(a, b) => {
                let (a, b) = self.two(*a, *b, env)?;
                Ok(self.emit_op(ty, Alu::And, smallvec![a, b], body))
            }
            InstKind::Or(a, b) => {
                let (a, b) = self.two(*a, *b, env)?;
                Ok(self.emit_op(ty, Alu::Or, smallvec![a, b], body))
            }
            InstKind::Xor(a, b) => {
                let (a, b) = self.two(*a, *b, env)?;
                Ok(self.emit_op(ty, Alu::Xor, smallvec![a, b], body))
            }
            InstKind::Shl(a, b) => {
                let (a, b) = self.two(*a, *b, env)?;
                Ok(self.emit_op(ty, Alu::Shl, smallvec![a, b], body))
            }
            InstKind::LShr(a, b) => {
                let (a, b) = self.two(*a, *b, env)?;
                Ok(self.emit_op(ty, Alu::Shr { arithmetic: false }, smallvec![a, b], body))
            }
            InstKind::AShr(a, b) => {
                let (a, b) = self.two(*a, *b, env)?;
                Ok(self.emit_op(ty, Alu::Shr { arithmetic: true }, smallvec![a, b], body))
            }
            InstKind::Not(a) => {
                let a = self.src_of(*a, env)?;
                Ok(self.emit_op(ty, Alu::Not, smallvec![a], body))
            }
            InstKind::Neg(a) | InstKind::FNeg(a) => {
                let a = self.src_of(*a, env)?;
                Ok(self.emit_op(ty, Alu::Neg, smallvec![a], body))
            }
            InstKind::Min { a, b } => {
                let (a, b) = self.two(*a, *b, env)?;
                Ok(self.emit_op(ty, Alu::Min, smallvec![a, b], body))
            }
            InstKind::Max { a, b } => {
                let (a, b) = self.two(*a, *b, env)?;
                Ok(self.emit_op(ty, Alu::Max, smallvec![a, b], body))
            }
            InstKind::Sqrt(a) => {
                let a = self.src_of(*a, env)?;
                Ok(self.emit_op(ty, Alu::Sqrt, smallvec![a], body))
            }
            InstKind::Floor(a) => {
                let a = self.src_of(*a, env)?;
                Ok(self.emit_op(ty, Alu::Floor, smallvec![a], body))
            }
            InstKind::Ceil(a) => {
                let a = self.src_of(*a, env)?;
                Ok(self.emit_op(ty, Alu::Ceil, smallvec![a], body))
            }
            InstKind::Icmp { pred, lhs, rhs } => {
                let (a, b) = self.two(*lhs, *rhs, env)?;
                Ok(self.emit_op(ty, Alu::Cmp(icmp_code(*pred)), smallvec![a, b], body))
            }
            InstKind::Fcmp { pred, lhs, rhs } => {
                let (a, b) = self.two(*lhs, *rhs, env)?;
                Ok(self.emit_op(ty, Alu::Cmp(fcmp_code(*pred)), smallvec![a, b], body))
            }
            InstKind::Zext(a) | InstKind::Sext(a) | InstKind::Trunc(a) => {
                let src_ty = mir_reg_ty(&self.func.values[*a].ty);
                let a = self.src_of(*a, env)?;
                let op_kind = if src_ty == ty {
                    Alu::Mov
                } else {
                    match kind {
                        InstKind::Zext(_) => Alu::Zext,
                        InstKind::Sext(_) => Alu::Sext,
                        _ => Alu::Trunc,
                    }
                };
                Ok(self.emit_op(ty, op_kind, smallvec![a], body))
            }
            InstKind::SItoF(a) => {
                let a = self.src_of(*a, env)?;
                Ok(self.emit_op(ty, Alu::IToF { unsigned: false }, smallvec![a], body))
            }
            InstKind::UItoF(a) => {
                let a = self.src_of(*a, env)?;
                Ok(self.emit_op(ty, Alu::IToF { unsigned: true }, smallvec![a], body))
            }
            InstKind::SFtoI(a) => {
                let a = self.src_of(*a, env)?;
                Ok(self.emit_op(ty, Alu::FToI { unsigned: false }, smallvec![a], body))
            }
            InstKind::UFtoI(a) => {
                let a = self.src_of(*a, env)?;
                Ok(self.emit_op(ty, Alu::FToI { unsigned: true }, smallvec![a], body))
            }
            InstKind::Bitcast(a) => {
                let a = self.src_of(*a, env)?;
                Ok(self.emit_op(ty, Alu::Bitcast, smallvec![a], body))
            }
            InstKind::Select { cond, then_val, else_val } => {
                let cond = self.src_of(*cond, env)?;
                let a = self.src_of(*then_val, env)?;
                let b = self.src_of(*else_val, env)?;
                Ok(self.emit_op(ty, Alu::Sel, smallvec![cond, a, b], body))
            }
            InstKind::Splat(v) => {
                // A scalar source feeds every lane of the vector dst.
                let v = self.src_of(*v, env)?;
                Ok(self.emit_op(ty, Alu::Mov, smallvec![v], body))
            }
            InstKind::ShuffleVector { lhs, rhs, lanes } => {
                let a = self.src_of(*lhs, env)?;
                let b = self.src_of(*rhs, env)?;
                Ok(self.emit_op(ty, Alu::Shuffle { lanes: lanes.clone() }, smallvec![a, b], body))
            }
            other => Err(format!("prism: operation {} has no shader form", glcc_mir::display::inst_str(self.func, other))),
        }
    }

    fn emit_op(&mut self, ty: RegTy, kind: Alu, srcs: SmallVec<[Src; 3]>, body: &mut Body) -> VReg {
        let dst = self.push_reg(ty);
        body.stmts.push(Stmt::Op(Op { dst, kind, srcs }));
        dst
    }

    fn two(&mut self, a: Value, b: Value, env: &mut HashMap<Value, PVal>) -> Result<(Src, Src), String> {
        let a = self.src_of(a, env)?;
        let b = self.src_of(b, env)?;
        Ok((a, b))
    }
}

/// Rebuild a source with a new swizzle and negate flag.
fn reswizzle(src: Src, swizzle: Option<Swizzle>, negate: bool) -> Src {
    match src {
        Src::VReg { v, negate: old, .. } => Src::VReg { v, swizzle, negate: old ^ negate },
        Src::Input { input, negate: old, .. } => Src::Input {
            input,
            swizzle,
            negate: old ^ negate,
        },
        Src::Uniform {
            object, reg, negate: old, rel, ..
        } => Src::Uniform {
            object,
            reg,
            swizzle,
            negate: old ^ negate,
            rel,
        },
        Src::Undef => Src::Undef,
        Src::ConstF32(value) => Src::ConstF32(if negate { -value } else { value }),
        Src::ConstI32(value) => Src::ConstI32(if negate { -value } else { value }),
    }
}

trait SrcExt {
    fn vreg(&self) -> Option<VReg>;
}

impl SrcExt for Src {
    fn vreg(&self) -> Option<VReg> {
        match self {
            Src::VReg { v, .. } => Some(*v),
            _ => None,
        }
    }
}
