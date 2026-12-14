//! Prepared MIR → shokado IR, in one structurizing walk.
//!
//! The prism profile guarantees a reducible, goto-free CFG, so the
//! MIR reconstructs into shokado's structured control flow directly:
//! dominator back edges give loops, stop-restricted forward
//! reachability gives branch joins, and every remaining edge is a
//! break, continue, or return. Emission happens during the walk
//! (like shokado's own frontend): MIR block parameters become SKD
//! phis at joins — two operands after an `if`, `continues + 1` at a
//! loop head (pre-counted from the MIR edges, patched as continues
//! are emitted), one per break after a loop.
//!
//! Values flow as [`Shape`]s: a single SKD operand, a flattened
//! aggregate of leaf shapes (interface structs, uniform loads,
//! locals after SROA), a global address mid-resolution, or an opaque
//! pointer. Constants are literal operands until a vector or
//! aggregate shape forces a construct.

use std::collections::{HashMap, HashSet};
use std::format;
use std::vec;
use std::vec::Vec;


use glcc_mir::ir::{Block, Const, Def, FcmpPred, Function, Global, IcmpPred, Inst, InstKind, Module, Terminator, Value};
use glcc_mir::passes::DomInfo;
use glcc_mir::GepIndex;
use glcc_mir::Ty as MirTy;

use crate::interface::{leaf_input_binding, leaf_output_binding, Interface, Stage};
use crate::sys::{Binding, Operand, Skd, Type};
use crate::types::{self, TypeCache};

#[derive(Debug, Clone)]
enum Shape {
    One(Operand),
    Agg(Vec<Shape>),
    Global(Global),
    Ptr { global: Global, path: Vec<PathElem> },
    Other,
}

#[derive(Debug, Clone)]
enum PathElem {
    Field(u32),
    Index(u64),
    Dyn(Value),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StopKind {
    Join,
    Continue,
    Break,
    CaseEntry,
}

struct Walked {
    exits: HashMap<Block, Vec<Vec<Operand>>>,
    /// The current frame's flow terminated on every path (a return,
    /// break, continue, or kill terminator was emitted).
    ended: bool,
}

struct LoopCtx {
    header: Block,
    sig_params: usize,
    /// Flattened carried-leaf operands collected per continue edge,
    /// in emission (builder-edge) order.
    continues: Vec<Vec<Operand>>,
    /// Per break: exit-block params flattened, then carried header
    /// params flattened — the extra carried phis let header values
    /// stay live after the loop.
    breaks: Vec<Vec<Operand>>,
    /// Values defined in the loop body and used after it; they ride
    /// the exit phis after the carried slots.
    live_after: Vec<Value>,
    /// Head phi value ids per flattened carried leaf.
    head_phis: Vec<u32>,
    head_capacity: usize,
}

type Env = HashMap<Value, Shape>;

pub struct Lowerer<'a> {
    skd: Skd,
    types: TypeCache,
    interface: &'a Interface,
    module: &'a Module,
    func: &'a Function,
    dom: DomInfo,
    visited: HashSet<Block>,
    orig_entry: Block,
    uniform_skds: Vec<(u32, Type)>,
    sampler_skds: Vec<(u32, u32, Type)>,
    loops: Vec<LoopCtx>,
}

/// Build the shokado module for the entry point; the returned `Skd`
/// is finished and verified.
pub fn run(interface: &Interface, module: &Module, func: &Function) -> Result<Skd, String> {
    let mut lw = Lowerer {
        skd: Skd::new()?,
        types: TypeCache::new(),
        interface,
        module,
        func,
        dom: DomInfo::compute(func, &func.reachable_blocks()),
        visited: HashSet::new(),
        orig_entry: real_entry(func),
        uniform_skds: Vec::new(),
        sampler_skds: Vec::new(),
        loops: Vec::new(),
    };
    lw.build_module()?;
    Ok(lw.skd)
}

fn real_entry(func: &Function) -> Block {
    let mut block = func.entry;
    loop {
        if !func.blocks[block].params.is_empty() {
            return block;
        }
        match &func.blocks[block].term {
            Some(Terminator::Br { dest, .. }) => block = *dest,
            _ => return block,
        }
    }
}

impl<'a> Lowerer<'a> {
    fn build_module(&mut self) -> Result<(), String> {
        self.declare_resources()?;
        self.build_function()?;
        self.skd.finish()?;
        if std::env::var_os("GLCC_PRISM_DEBUG").is_some() {
            if let Ok(text) = self.skd.print() {
                eprintln!("=== shokado module ===\n{text}");
            }
        }
        if std::env::var_os("GLCC_PRISM_NO_VERIFY").is_none() {
            self.skd.verify()?;
        }
        Ok(())
    }

    fn declare_resources(&mut self) -> Result<(), String> {
        for uniform in &self.interface.uniforms {
            let (_, mir_ty) = self
                .module
                .globals
                .iter()
                .find(|g| g.name == uniform.name)
                .map(|g| (g.name.clone(), g.ty.clone()))
                .ok_or_else(|| format!("prism: uniform '{}' has no MIR global", uniform.name))?;
            let ty = self.types.mir_ty(&mut self.skd, &mir_ty, true)?;
            let number = self.uniform_skds.len() as u32;
            let id = self
                .skd
                .global_bind(&uniform.name, ty, &Binding::kind("constant", number))?;
            self.uniform_skds.push((id, ty));
        }
        let texel = self.skd.scalar("float", 32)?;
        let texture_ty = self.skd.image(texel, 2, "texture")?;
        let sampled_ty = self.skd.image(texel, 2, "sampled")?;
        for (i, sampler) in self.interface.samplers.iter().enumerate() {
            let tex = self.skd.global_bind(
                &format!("{}.texture", sampler.name),
                texture_ty,
                &Binding::kind("texture", i as u32),
            )?;
            let sampler_ty = self.skd.sampler();
            let samp = self.skd.global_bind(
                &format!("{}.sampler", sampler.name),
                sampler_ty,
                &Binding::kind("sampler", i as u32),
            )?;
            self.sampler_skds.push((tex, samp, sampled_ty));
        }
        Ok(())
    }

    fn build_function(&mut self) -> Result<(), String> {
        let interface = self.interface;
        // Signature: regular input leaves, then context leaves
        // (fragment POSITION), result = output struct or void.
        let mut param_tys: Vec<Type> = Vec::new();
        let mut input_bindings: Vec<Binding> = Vec::new();
        for (i, leaf) in interface.inputs.iter().enumerate() {
            if leaf.context {
                continue;
            }
            param_tys.push(types::leaf_type(&mut self.skd, leaf.ty)?);
            input_bindings.push(leaf_input_binding(interface.stage, input_bindings.len() as u32, leaf)?);
            let _ = i;
        }
        let n_regular = param_tys.len();
        let mut n_contexts = 0u32;
        for leaf in &interface.inputs {
            if leaf.context {
                param_tys.push(types::leaf_type(&mut self.skd, leaf.ty)?);
                n_contexts += 1;
            }
        }
        let result_ty = if interface.outputs.is_empty() {
            self.skd.void()
        } else {
            let ret_ty = self.func.sig.ret.clone();
            self.types.mir_ty(&mut self.skd, &ret_ty, false)?
        };
        let sig = self.skd.sig(result_ty, &param_tys, n_contexts)?;
        let mut output_bindings: Vec<Binding> = Vec::new();
        for leaf in &interface.outputs {
            output_bindings.push(leaf_output_binding(interface.stage, leaf)?);
        }
        self.skd.function_begin(
            &interface.entry,
            sig,
            interface.stage.shokado_name(),
            &input_bindings,
            &output_bindings,
        )?;

        // Entry environment: one aggregate of parameter operands per
        // MIR entry parameter, leaves in interface order.
        let mut env: Env = HashMap::new();
        let mut regular = 0u32;
        let mut leaf_operands: Vec<Operand> = Vec::new();
        for leaf in &interface.inputs {
            if leaf.context {
                leaf_operands.push(Operand::value(n_regular as u32 + 1));
            } else {
                regular += 1;
                leaf_operands.push(Operand::value(regular));
            }
        }
        let mut cursor = 0usize;
        for param in self.func.blocks[self.orig_entry].params.clone() {
            let ty = self.func.values[param].ty.clone();
            let leaves = types::leaves_of(&ty)?;
            let count = leaves.len();
            if cursor + count > leaf_operands.len() {
                return Err("prism: entry parameters do not match the interface".to_string());
            }
            let shape = shape_from_leaves(&ty, leaf_operands[cursor..cursor + count].to_vec())?;
            env.insert(param, shape);
            cursor += count;
        }
        if cursor != leaf_operands.len() {
            return Err("prism: entry parameters do not match the interface".to_string());
        }

        self.skd.block_begin(0)?;
        let stops: HashMap<Block, StopKind> = HashMap::new();
        let walked = self.walk(self.func.entry, &mut env, &stops)?;
        if !walked.exits.is_empty() {
            return Err("prism: control flow leaves the entry point without a return".to_string());
        }
        if !walked.ended {
            self.skd.terminator("kill", &[])?;
        }
        self.skd.block_end()?;
        self.skd.function_end()?;
        Ok(())
    }

    // -- entry / shapes -------------------------------------------------

    fn shape_of(&mut self, v: Value, env: &Env) -> Result<Shape, String> {
        if let Some(s) = env.get(&v) {
            return Ok(s.clone());
        }
        match &self.func.values[v].def {
            Def::Const(c) => self.const_shape(&self.func.values[v].ty, c),
            Def::Inst(id) => match &self.func.insts[*id].kind {
                InstKind::GlobalAddr { global } => Ok(Shape::Global(*global)),
                _ => Err(format!("prism: operand %{v:?} defined outside the reachable region")),
            },
            _ => Err(format!("prism: operand %{v:?} defined outside the reachable region")),
        }
    }

    fn operand_of(&mut self, v: Value, env: &Env) -> Result<Operand, String> {
        match self.shape_of(v, env)? {
            Shape::One(op) => Ok(op),
            Shape::Agg(_) => Err("prism: an aggregate flowed into an operand".to_string()),
            Shape::Global(g) => Err(format!("prism: global '{}' used as a value", self.global_name(g))),
            _ => Err("prism: a pointer flowed into an operand".to_string()),
        }
    }

    fn flatten_shape(&mut self, shape: &Shape) -> Result<Vec<Operand>, String> {
        match shape {
            Shape::One(op) => Ok(vec![*op]),
            Shape::Agg(leaves) => {
                let mut out = Vec::new();
                for l in leaves {
                    out.extend(self.flatten_shape(l)?);
                }
                Ok(out)
            }
            Shape::Global(g) => Err(format!("prism: global '{}' used as a value", self.global_name(*g))),
            _ => Err("prism: a pointer flowed into a phi".to_string()),
        }
    }

    fn const_shape(&mut self, ty: &MirTy, c: &Const) -> Result<Shape, String> {
        match c {
            Const::Zero => self.zero_shape(ty),
            Const::Undef => self.undef_shape(ty),
            Const::Int { value, .. } => self.int_const_shape(ty, *value),
            Const::Float { bits, .. } => match ty {
                MirTy::Float(_) => {
                    let t = self.types.mir_ty(&mut self.skd, ty, false)?;
                    Ok(Shape::One(self.skd.literal(t, *bits as u64)))
                }
                MirTy::Vector { .. } => {
                    let elem = match ty {
                        MirTy::Vector { elem, .. } => (**elem).clone(),
                        _ => unreachable!(),
                    };
                    let et = self.types.mir_ty(&mut self.skd, &elem, false)?;
                    let lanes = match ty {
                        MirTy::Vector { lanes, .. } => *lanes,
                        _ => unreachable!(),
                    };
                    let lit = self.skd.literal(et, *bits as u64);
                    let ops = vec![lit; lanes as usize];
                    let vt = self.types.mir_ty(&mut self.skd, ty, false)?;
                    Ok(Shape::One(self.skd.build("construct", vt, &ops)?))
                }
                _ => Err("prism: float constant with non-float type".to_string()),
            },
            Const::Null => Err("prism: null constant in a shader".to_string()),
            Const::Bytes(_) => Err("prism: byte-image constant in a shader".to_string()),
        }
    }

    fn int_const_shape(&mut self, ty: &MirTy, value: i128) -> Result<Shape, String> {
        match ty {
            MirTy::Vector { .. } => {
                let vt = self.types.mir_ty(&mut self.skd, ty, false)?;
                Ok(Shape::One(self.skd.number(vt, value as i64)?))
            }
            MirTy::Struct { fields, .. } => {
                let mut leaves = Vec::new();
                for f in fields {
                    leaves.push(self.int_const_shape(f, value)?);
                }
                Ok(Shape::Agg(leaves))
            }
            MirTy::Array { elem, len } => {
                let mut leaves = Vec::new();
                for _ in 0..*len {
                    leaves.push(self.int_const_shape(elem, value)?);
                }
                Ok(Shape::Agg(leaves))
            }
            _ => {
                let t = self.types.mir_ty(&mut self.skd, ty, false)?;
                Ok(Shape::One(self.skd.literal(t, value as u64)))
            }
        }
    }

    fn zero_shape(&mut self, ty: &MirTy) -> Result<Shape, String> {
        match ty {
            MirTy::Struct { fields, .. } => {
                let mut leaves = Vec::new();
                for f in fields {
                    leaves.push(self.zero_shape(f)?);
                }
                Ok(Shape::Agg(leaves))
            }
            MirTy::Array { elem, len } => {
                let mut leaves = Vec::new();
                for _ in 0..*len {
                    leaves.push(self.zero_shape(elem)?);
                }
                Ok(Shape::Agg(leaves))
            }
            MirTy::Vector { .. } => {
                let vt = self.types.mir_ty(&mut self.skd, ty, false)?;
                Ok(Shape::One(self.skd.number(vt, 0)?))
            }
            _ => {
                let t = self.types.mir_ty(&mut self.skd, ty, false)?;
                Ok(Shape::One(self.skd.literal(t, 0)))
            }
        }
    }

    fn undef_shape(&mut self, ty: &MirTy) -> Result<Shape, String> {
        match ty {
            MirTy::Struct { fields, .. } => {
                let mut leaves = Vec::new();
                for f in fields {
                    leaves.push(self.undef_shape(f)?);
                }
                Ok(Shape::Agg(leaves))
            }
            MirTy::Array { elem, len } => {
                let mut leaves = Vec::new();
                for _ in 0..*len {
                    leaves.push(self.undef_shape(elem)?);
                }
                Ok(Shape::Agg(leaves))
            }
            _ => {
                let t = self.types.mir_ty(&mut self.skd, ty, false)?;
                Ok(Shape::One(self.skd.build("undef", t, &[])?))
            }
        }
    }

    fn lit_u32(&mut self, imm: u64) -> Result<Operand, String> {
        let t = self.skd.scalar("uint", 32)?;
        Ok(self.skd.literal(t, imm))
    }

    fn global_name(&self, g: Global) -> String {
        self.module.globals[g].name.clone()
    }

    // -- the walk ---------------------------------------------------------

    fn walk(&mut self, start: Block, env: &mut Env, stops: &HashMap<Block, StopKind>) -> Result<Walked, String> {
        self.walk_inner(start, env, stops, false)
    }

    fn walk_inner(
        &mut self,
        start: Block,
        env: &mut Env,
        stops: &HashMap<Block, StopKind>,
        entering: bool,
    ) -> Result<Walked, String> {
        if !entering && let Some(kind) = stops.get(&start) {
            return self.finish_stop(*kind, start, env, HashMap::new());
        }
        let mut exits: HashMap<Block, Vec<Vec<Operand>>> = HashMap::new();
        let mut block = start;
        let mut first = entering;
        loop {
            if !first {
                let natural = self.natural_loop(block);
                if !natural.is_empty() {
                    let built = self.build_loop(block, natural, env, stops)?;
                    merge_exits(&mut exits, built.exits);
                    return Ok(Walked { exits, ended: built.ended });
                }
            }
            first = false;
            if !self.visited.insert(block) {
                return Err("prism: control flow is not tree-structured (a block merged outside a join)".to_string());
            }
            for inst in self.func.blocks[block].insts.clone() {
                self.lower_inst(inst, env)?;
            }
            let Some(term) = self.func.blocks[block].term.clone() else {
                return Err("prism: block without a terminator".to_string());
            };
            match term {
                Terminator::Return { val } => {
                    self.emit_return(val, env)?;
                    return Ok(Walked { exits, ended: true });
                }
                Terminator::Unreachable => {
                    self.skd.terminator("kill", &[])?;
                    return Ok(Walked { exits, ended: true });
                }
                Terminator::Br { dest, args } => {
                    self.rename(dest, &args, env)?;
                    if let Some(kind) = stops.get(&dest) {
                        let mut w = self.finish_stop(*kind, dest, env, exits)?;
                        w.ended = *kind != StopKind::Join;
                        return Ok(w);
                    }
                    block = dest;
                }
                Terminator::CondBr { cond, then_block, else_block, then_args, else_args } => {
                    if then_block == else_block {
                        self.rename(then_block, &then_args, env)?;
                        if let Some(kind) = stops.get(&then_block) {
                            let mut w = self.finish_stop(*kind, then_block, env, exits)?;
                            w.ended = *kind != StopKind::Join;
                            return Ok(w);
                        }
                        block = then_block;
                        continue;
                    }
                    // Constant condition: walk the taken arm inline.
                    if let Some(taken) = self.const_cond(cond, env)? {
                        let (dest, args) = if taken {
                            (then_block, &then_args)
                        } else {
                            (else_block, &else_args)
                        };
                        self.rename(dest, args, env)?;
                        if let Some(kind) = stops.get(&dest) {
                            let mut w = self.finish_stop(*kind, dest, env, exits)?;
                            w.ended = *kind != StopKind::Join;
                            return Ok(w);
                        }
                        block = dest;
                        continue;
                    }
                    let join = self.branch_join(block, &[then_block, else_block], stops);
                    let mut arm_stops = stops.clone();
                    let mut join_is_new = false;
                    if let Some(j) = join
                        && !stops.contains_key(&j)
                    {
                        arm_stops.insert(j, StopKind::Join);
                        join_is_new = true;
                    }
                    let cond_op = self.cond_operand(cond, env)?;
                    let then_id = self.skd.build_if(cond_op)?;
                    let mut then_env = env.clone();
                    self.rename(then_block, &then_args, &mut then_env)?;
                    let then_walk = self.arm(then_id, then_block, &mut then_env, &arm_stops)?;
                    let mut else_env = env.clone();
                    self.rename(else_block, &else_args, &mut else_env)?;
                    let else_walk = self.arm(then_id + 1, else_block, &mut else_env, &arm_stops)?;
                    let mut then_exits = then_walk.0.exits;
                    let mut else_exits = else_walk.0.exits;
                    let then_ended = then_walk.0.ended;
                    let else_ended = else_walk.0.ended;
                    match join {
                        Some(j) if join_is_new => {
                            let then_edge = take_single(&mut then_exits, j)?;
                            let else_edge = take_single(&mut else_exits, j)?;
                            // Outer-join edges from the arms may carry
                            // values defined in nested scopes; lift
                            // them through phis in this frame.
                            self.lift_join_edges(&mut then_exits, &mut else_exits, &mut exits)?;
                            let ops = self.make_phis(j, then_edge, else_edge)?;
                            self.bind_block_params(j, ops, env)?;
                            block = j;
                        }
                        _ => {
                            // No new join: flows either reach an
                            // enclosing join (lifted through local
                            // phis so operands are defined at this
                            // frame's yields) or all paths terminate.
                            let any_join = !then_exits.is_empty() || !else_exits.is_empty();
                            self.lift_join_edges(&mut then_exits, &mut else_exits, &mut exits)?;
                            if any_join {
                                return Ok(Walked { exits, ended: false });
                            }
                            return Ok(Walked { exits, ended: then_ended && else_ended });
                        }
                    }
                }
                Terminator::Switch { scrutinee, cases, default } => {
                    if cases.is_empty() {
                        self.rename(default, &[], env)?;
                        if let Some(kind) = stops.get(&default) {
                            let w = self.finish_stop(*kind, default, env, exits)?;
                            return Ok(w);
                        }
                        block = default;
                        continue;
                    }
                    let join = self.branch_join(
                        block,
                        &cases.iter().map(|(_, b)| *b).chain([default]).collect::<Vec<_>>(),
                        stops,
                    );
                    let mut arm_stops = stops.clone();
                    let mut join_is_new = false;
                    if let Some(j) = join
                        && !stops.contains_key(&j)
                    {
                        arm_stops.insert(j, StopKind::Join);
                        join_is_new = true;
                    }
                    for (_, target) in &cases {
                        arm_stops.entry(*target).or_insert(StopKind::CaseEntry);
                    }
                    arm_stops.entry(default).or_insert(StopKind::CaseEntry);
                    let scrut = self.operand_of(scrutinee, env)?;
                    let scrut_ty = self.func.values[scrutinee].ty.clone();
                    let (mut chain_walk, edge) = self.switch_chain(
                        scrut,
                        &scrut_ty,
                        &cases,
                        default,
                        env,
                        &arm_stops,
                        join,
                    )?;
                    if join_is_new {
                        let j = join.expect("join known");
                        let ops = edge.ok_or("prism: switch does not reach its join")?;
                        self.bind_block_params(j, ops, env)?;
                        merge_exits(&mut exits, chain_walk.exits.drain().collect());
                        block = j;
                        continue;
                    }
                    if let (Some(j), Some(ops)) = (join, edge) {
                        exits.entry(j).or_default().push(ops);
                    }
                    merge_exits(&mut exits, chain_walk.exits);
                    return Ok(Walked { exits, ended: chain_walk.ended });
                }
                Terminator::Invoke { .. } | Terminator::Resume { .. } => {
                    return Err("prism: exception control flow in a shader".to_string());
                }
            }
        }
    }

    /// One if arm: begin its frame, walk, yield when the flow falls
    /// through, end the frame.
    fn arm(
        &mut self,
        block_id: u32,
        start: Block,
        env: &mut Env,
        stops: &HashMap<Block, StopKind>,
    ) -> Result<(Walked,), String> {
        self.skd.block_begin(block_id)?;
        let walked = self.walk(start, env, stops)?;
        if !walked.ended {
            self.skd.terminator("yield", &[])?;
        }
        self.skd.block_end()?;
        Ok((walked,))
    }

    fn finish_stop(
        &mut self,
        kind: StopKind,
        block: Block,
        env: &mut Env,
        mut exits: HashMap<Block, Vec<Vec<Operand>>>,
    ) -> Result<Walked, String> {
        let mut ops: Vec<Operand> = Vec::new();
        for param in self.func.blocks[block].params.clone() {
            let shape = self
                .shape_of(param, env)
                .map_err(|_| format!("prism: edge into a stop has an unbound parameter"))?;
            ops.extend(self.flatten_shape(&shape)?);
        }
        match kind {
            StopKind::Join => {
                exits.entry(block).or_default().push(ops);
                Ok(Walked { exits, ended: false })
            }
            StopKind::Continue => {
                let ctx = self.loops.last_mut().ok_or("prism: continue outside a loop")?;
                ctx.continues.push(ops);
                self.skd.terminator("continue", &[])?;
                Ok(Walked { exits, ended: true })
            }
            StopKind::Break => {
                let (header, sig_params, live_after) = {
                    let ctx = self.loops.last().ok_or("prism: break outside a loop")?;
                    (ctx.header, ctx.sig_params, ctx.live_after.clone())
                };
                for param in self.func.blocks[header].params.iter().skip(sig_params) {
                    let shape = self.shape_of(*param, env)?;
                    ops.extend(self.flatten_shape(&shape)?);
                }
                for v in live_after {
                    match self.shape_of(v, env) {
                        Ok(shape) => ops.extend(self.flatten_shape(&shape)?),
                        Err(_) => {
                            let n = types::leaves_of(&self.func.values[v].ty)?.len();
                            ops.extend(vec![Operand::NONE; n]);
                        }
                    }
                }
                let ctx = self.loops.last_mut().ok_or("prism: break outside a loop")?;
                ctx.breaks.push(ops);
                self.skd.terminator("break", &[])?;
                Ok(Walked { exits, ended: true })
            }
            StopKind::CaseEntry => {
                Err("prism: switch fallthrough is not supported; end each case with break".to_string())
            }
        }
    }

    fn rename(&mut self, dest: Block, args: &[Value], env: &mut Env) -> Result<(), String> {
        let params = self.func.blocks[dest].params.clone();
        if params.len() != args.len() {
            return Err("prism: edge arity mismatch".to_string());
        }
        let mut shapes = Vec::with_capacity(args.len());
        for arg in args {
            shapes.push(self.shape_of(*arg, env)?);
        }
        for (param, shape) in params.iter().zip(shapes) {
            env.insert(*param, shape);
        }
        Ok(())
    }

    /// Bind a block's parameters from flattened leaf operands.
    fn bind_block_params(&mut self, block: Block, ops: Vec<Operand>, env: &mut Env) -> Result<(), String> {
        let mut cursor = 0usize;
        for param in self.func.blocks[block].params.clone() {
            let ty = self.func.values[param].ty.clone();
            let count = types::leaves_of(&ty)?.len();
            if cursor + count > ops.len() {
                return Err("prism: join arity mismatch".to_string());
            }
            let shape = shape_from_leaves(&ty, ops[cursor..cursor + count].to_vec())?;
            env.insert(param, shape);
            cursor += count;
        }
        if cursor != ops.len() {
            return Err("prism: join arity mismatch".to_string());
        }
        Ok(())
    }

    fn bind_carried(
        &mut self,
        params: &[Value],
        sig_params: usize,
        ops: Vec<Operand>,
        env: &mut Env,
    ) -> Result<(), String> {
        let mut cursor = 0usize;
        for param in params.iter().skip(sig_params) {
            let ty = self.func.values[*param].ty.clone();
            let count = types::leaves_of(&ty)?.len();
            if cursor + count > ops.len() {
                return Err("prism: carried arity mismatch after loop".to_string());
            }
            let shape = shape_from_leaves(&ty, ops[cursor..cursor + count].to_vec())?;
            env.insert(*param, shape);
            cursor += count;
        }
        Ok(())
    }

    /// Join phis for `join`'s parameters from the two arm edges
    /// (either may be absent when that arm terminated).
    fn make_phis(
        &mut self,
        join: Block,
        then_edge: Option<Vec<Operand>>,
        else_edge: Option<Vec<Operand>>,
    ) -> Result<Vec<Operand>, String> {
        let mut leaf_tys: Vec<MirTy> = Vec::new();
        for param in &self.func.blocks[join].params {
            types::flatten_ty(&self.func.values[*param].ty, &mut leaf_tys)?;
        }
        let mut out = Vec::with_capacity(leaf_tys.len());
        for (i, leaf_ty) in leaf_tys.iter().enumerate() {
            let then_op = then_edge.as_ref().and_then(|e| e.get(i).copied()).unwrap_or(Operand::NONE);
            let else_op = else_edge.as_ref().and_then(|e| e.get(i).copied()).unwrap_or(Operand::NONE);
            if leaf_ty_is_ptr(leaf_ty) {
                return Err("prism: pointer-typed join".to_string());
            }
            let t = self.types.mir_ty(&mut self.skd, leaf_ty, false)?;
            let phi = self.skd.build("phi", t, &[then_op, else_op])?;
            out.push(phi);
        }
        Ok(out)
    }

    /// Lift outer-join edges recorded by both arms through phis in
    /// the current frame: arm operands may be defined in nested
    /// scopes that do not reach this frame's yields.
    fn lift_join_edges(
        &mut self,
        then_exits: &mut HashMap<Block, Vec<Vec<Operand>>>,
        else_exits: &mut HashMap<Block, Vec<Vec<Operand>>>,
        exits: &mut HashMap<Block, Vec<Vec<Operand>>>,
    ) -> Result<(), String> {
        let mut joins: Vec<Block> = Vec::new();
        for j in then_exits.keys().chain(else_exits.keys()) {
            if !joins.contains(j) {
                joins.push(*j);
            }
        }
        for j in joins {
            let then_edge = take_single(then_exits, j)?;
            let else_edge = take_single(else_exits, j)?;
            if then_edge.is_some() || else_edge.is_some() {
                let ops = self.make_phis(j, then_edge, else_edge)?;
                exits.entry(j).or_default().push(ops);
            }
        }
        Ok(())
    }

    fn const_cond(&mut self, cond: Value, env: &Env) -> Result<Option<bool>, String> {
        match self.shape_of(cond, env)? {
            Shape::One(op) if op.flags & 1 != 0 => Ok(Some(op.word != 0)),
            _ => Ok(None),
        }
    }

    fn cond_operand(&mut self, cond: Value, env: &Env) -> Result<Operand, String> {
        let op = self.operand_of(cond, env)?;
        let ty = self.func.values[cond].ty.clone();
        if types::is_bool_ty(&ty) {
            Ok(op)
        } else {
            // A non-bool condition (should not happen from MIR):
            // test against zero.
            let t = self.types.mir_ty(&mut self.skd, &ty, false)?;
            let zero = self.skd.literal(t, 0);
            let named = self.skd.named_type(t)?;
            let b32 = self.skd.scalar("bool", 32)?;
            self.skd.build("ine", b32, &[named, op, zero])
        }
    }

    fn emit_return(&mut self, val: Option<Value>, env: &mut Env) -> Result<(), String> {
        match val {
            None => {
                if !self.interface.outputs.is_empty() {
                    return Err("prism: entry returned nothing but the interface has outputs".to_string());
                }
                self.skd.terminator("return", &[])
            }
            Some(v) => {
                let ty = self.func.values[v].ty.clone();
                let shape = self.shape_of(v, env)?;
                let op = self.construct_value(&ty, &shape)?;
                self.skd.terminator("return", &[op])
            }
        }
    }

    /// Materialize a shape as one operand of `ty` (constructing
    /// aggregates bottom-up).
    fn construct_value(&mut self, ty: &MirTy, shape: &Shape) -> Result<Operand, String> {
        match (ty, shape) {
            (_, Shape::One(op)) => Ok(*op),
            (MirTy::Struct { fields, .. }, Shape::Agg(leaves)) => {
                if leaves.len() != fields.len() {
                    return Err("prism: aggregate shape mismatch at construct".to_string());
                }
                let mut ops = Vec::new();
                for (f, leaf) in fields.iter().zip(leaves) {
                    ops.push(self.construct_value(f, leaf)?);
                }
                let t = self.types.mir_ty(&mut self.skd, ty, false)?;
                self.skd.build("construct", t, &ops)
            }
            (MirTy::Array { elem, len }, Shape::Agg(leaves)) => {
                if leaves.len() as u64 != *len {
                    return Err("prism: aggregate shape mismatch at construct".to_string());
                }
                let mut ops = Vec::new();
                for leaf in leaves {
                    ops.push(self.construct_value(elem, leaf)?);
                }
                let t = self.types.mir_ty(&mut self.skd, ty, false)?;
                self.skd.build("construct", t, &ops)
            }
            _ => Err("prism: aggregate shape mismatch at construct".to_string()),
        }
    }

    // -- loops ------------------------------------------------------------

    fn build_loop(
        &mut self,
        header: Block,
        natural: Vec<Block>,
        env: &mut Env,
        stops: &HashMap<Block, StopKind>,
    ) -> Result<Walked, String> {
        let loop_set: HashSet<Block> = natural.iter().copied().collect();
        let mut exit_targets: Vec<Block> = Vec::new();
        for block in &loop_set {
            if let Some(term) = &self.func.blocks[*block].term {
                for succ in term.successors() {
                    if !loop_set.contains(&succ) && !exit_targets.contains(&succ) {
                        exit_targets.push(succ);
                    }
                }
            }
        }
        if exit_targets.len() > 1 {
            return Err("prism: loop exits to more than one block".to_string());
        }
        let exit = exit_targets.into_iter().next();

        let params = self.func.blocks[header].params.clone();
        let sig_params = if header == self.orig_entry {
            self.func.sig.params.len()
        } else {
            0
        };
        // Pre-count continues the walk will emit (one per MIR edge
        // to the header from inside the loop, degenerate cond-br
        // pairs counting once).
        let capacity = self.count_continues(header, &loop_set);

        let body_block = self.skd.build_loop()?;
        self.skd.block_begin(body_block)?;
        let live_after = self.loop_live_after(header, &loop_set);
        self.loops.push(LoopCtx {
            header,
            sig_params,
            live_after,
            continues: Vec::new(),
            breaks: Vec::new(),
            head_phis: Vec::new(),
            head_capacity: capacity,
        });
        let mut head_phis: Vec<u32> = Vec::new();
        let mut head_leaf_tys: Vec<MirTy> = Vec::new();
        for (index, param) in params.iter().enumerate() {
            let param_ty = self.func.values[*param].ty.clone();
            if index < sig_params {
                continue;
            }
            let init_shape = env
                .get(param)
                .cloned()
                .ok_or("prism: loop entry has no carried value")?;
            let init_ops = self.flatten_shape(&init_shape)?;
            let leaves = types::leaves_of(&param_ty)?;
            if init_ops.len() != leaves.len() {
                return Err("prism: loop entry arity mismatch".to_string());
            }
            let mut leaf_ops: Vec<Operand> = Vec::new();
            for (leaf_ty, init_op) in leaves.iter().zip(init_ops) {
                let mut operands = vec![init_op];
                operands.resize(capacity + 1, Operand::NONE);
                let t = self.types.mir_ty(&mut self.skd, leaf_ty, false)?;
                let phi = self.skd.build("phi", t, &operands)?;
                head_phis.push(phi.word());
                leaf_ops.push(phi);
                head_leaf_tys.push(leaf_ty.clone());
            }
            let shape = shape_from_leaves(&param_ty, leaf_ops)?;
            env.insert(*param, shape);
        }
        self.loops.last_mut().unwrap().head_phis = head_phis;

        let mut body_stops = stops.clone();
        body_stops.insert(header, StopKind::Continue);
        if let Some(e) = exit {
            body_stops.insert(e, StopKind::Break);
        }
        let mut body_env = env.clone();
        let body_walk = self.walk_inner(header, &mut body_env, &body_stops, true)?;
        let ctx = self.loops.pop().expect("loop ctx");
        if !body_walk.ended {
            // Fallthrough: continue with the carried values as they
            // stand (header params still map to their head phis).
            let mut ops: Vec<Operand> = Vec::new();
            for (index, param) in params.iter().enumerate() {
                if index < sig_params {
                    continue;
                }
                let shape = body_env
                    .get(param)
                    .cloned()
                    .ok_or("prism: loop fallthrough lost a carried value")?;
                ops.extend(self.flatten_shape(&shape)?);
            }
            let mut continues = ctx.continues.clone();
            continues.push(ops);
            self.skd.terminator("continue", &[])?;
            self.finish_loop_head(&ctx.head_phis, &continues)?;
        } else {
            self.finish_loop_head(&ctx.head_phis, &ctx.continues)?;
        }
        self.skd.block_end()?;
        // Exit phis (one per break) in the enclosing frame.
        let mut exits = body_walk.exits.clone();
        let ended = body_walk.ended;
        let Some(exit_block) = exit else {
            return Ok(Walked { exits, ended });
        };
        if ctx.breaks.is_empty() {
            // Infinite loop: the exit block is dead code; bind its
            // params to undefs so the walk can proceed textually.
            let mut undefs = Vec::new();
            for param in &self.func.blocks[exit_block].params {
                let pty = self.func.values[*param].ty.clone();
                for leaf in types::leaves_of(&pty)? {
                    undefs.push(self.undef_shape(&leaf)?);
                }
            }
            let mut cursor = 0usize;
            for param in self.func.blocks[exit_block].params.clone() {
                let pty = self.func.values[param].ty.clone();
                let count = types::leaves_of(&pty)?.len();
                env.insert(param, Shape::Agg(undefs[cursor..cursor + count].to_vec()));
                cursor += count;
            }
            for param in params.iter().skip(sig_params) {
                let pty = self.func.values[*param].ty.clone();
                env.insert(*param, self.undef_shape(&pty)?);
            }
            for v in &ctx.live_after {
                let pty = self.func.values[*v].ty.clone();
                env.insert(*v, self.undef_shape(&pty)?);
            }
            if stops.contains_key(&exit_block) {
                return Ok(Walked { exits, ended });
            }
            let cont = self.walk(exit_block, env, stops)?;
            merge_exits(&mut exits, cont.exits);
            return Ok(Walked { exits, ended: cont.ended });
        }
        let mut exit_leaf_tys: Vec<MirTy> = Vec::new();
        for param in &self.func.blocks[exit_block].params {
            types::flatten_ty(&self.func.values[*param].ty, &mut exit_leaf_tys)?;
        }
        let n_exit_leaves = exit_leaf_tys.len();
        let mut carried_leaf_tys: Vec<MirTy> = Vec::new();
        for param in params.iter().skip(sig_params) {
            types::flatten_ty(&self.func.values[*param].ty, &mut carried_leaf_tys)?;
        }
        let n_carried_leaves = carried_leaf_tys.len();
        let mut all_leaf_tys = exit_leaf_tys.clone();
        all_leaf_tys.extend(carried_leaf_tys.iter().cloned());
        for v in &ctx.live_after {
            types::flatten_ty(&self.func.values[*v].ty, &mut all_leaf_tys)?;
        }
        let live_after = ctx.live_after.clone();
        let bind_live = |lw: &mut Self, ops: &[Operand], env: &mut Env| -> Result<(), String> {
            let mut cursor = 0usize;
            for v in &live_after {
                let ty = lw.func.values[*v].ty.clone();
                let count = types::leaves_of(&ty)?.len();
                let shape = shape_from_leaves(&ty, ops[cursor..cursor + count].to_vec())?;
                env.insert(*v, shape);
                cursor += count;
            }
            Ok(())
        };
        let mut phi_ops: Vec<Operand> = Vec::with_capacity(all_leaf_tys.len());
        for (i, leaf_ty) in all_leaf_tys.iter().enumerate() {
            let ops: Vec<Operand> = ctx.breaks.iter().map(|b| b.get(i).copied().unwrap_or(Operand::NONE)).collect();
            let t = self.types.mir_ty(&mut self.skd, leaf_ty, false)?;
            phi_ops.push(self.skd.build("phi", t, &ops)?);
        }
        match stops.get(&exit_block) {
            None => {
                let carried_ops: Vec<Operand> = phi_ops[n_exit_leaves..n_exit_leaves + n_carried_leaves].to_vec();
                let live_ops: Vec<Operand> = phi_ops[n_exit_leaves + n_carried_leaves..].to_vec();
                self.bind_block_params(exit_block, phi_ops[..n_exit_leaves].to_vec(), env)?;
                self.bind_carried(&params, sig_params, carried_ops, env)?;
                bind_live(self, &live_ops, env)?;
                let cont = self.walk(exit_block, env, stops)?;
                merge_exits(&mut exits, cont.exits);
                Ok(Walked { exits, ended: cont.ended })
            }
            Some(StopKind::Join) => {
                // The join edge carries exit params only; carried
                // and live-after values are re-bound from the phis
                // for any later use inside this arm.
                let carried_ops: Vec<Operand> = phi_ops[n_exit_leaves..n_exit_leaves + n_carried_leaves].to_vec();
                let live_ops: Vec<Operand> = phi_ops[n_exit_leaves + n_carried_leaves..].to_vec();
                self.bind_carried(&params, sig_params, carried_ops, env)?;
                bind_live(self, &live_ops, env)?;
                exits.entry(exit_block).or_default().push(phi_ops[..n_exit_leaves].to_vec());
                Ok(Walked { exits, ended: false })
            }
            Some(StopKind::Break) | Some(StopKind::Continue) => {
                let kind = *stops.get(&exit_block).unwrap();
                self.bind_block_params(exit_block, phi_ops[..n_exit_leaves].to_vec(), env)?;
                let carried_ops: Vec<Operand> = phi_ops[n_exit_leaves..n_exit_leaves + n_carried_leaves].to_vec();
                let live_ops: Vec<Operand> = phi_ops[n_exit_leaves + n_carried_leaves..].to_vec();
                self.bind_carried(&params, sig_params, carried_ops, env)?;
                bind_live(self, &live_ops, env)?;
                let (outer_header, outer_sig, outer_live) = {
                    let outer = self.loops.last().ok_or("prism: loop edge outside a loop")?;
                    (outer.header, outer.sig_params, outer.live_after.clone())
                };
                let mut ops: Vec<Operand> = Vec::new();
                let targets: Vec<Value> = if kind == StopKind::Break {
                    let mut v: Vec<Value> = self.func.blocks[exit_block].params.clone();
                    v.extend(self.func.blocks[outer_header].params.iter().skip(outer_sig).copied());
                    v.extend(outer_live.iter().copied());
                    v
                } else {
                    self.func.blocks[outer_header].params.clone()
                };
                for param in targets {
                    match self.shape_of(param, env) {
                        Ok(shape) => ops.extend(self.flatten_shape(&shape)?),
                        Err(_) => {
                            let n = types::leaves_of(&self.func.values[param].ty)?.len();
                            ops.extend(vec![Operand::NONE; n]);
                        }
                    }
                }
                let outer = self.loops.last_mut().ok_or("prism: loop edge outside a loop")?;
                match kind {
                    StopKind::Break => outer.breaks.push(ops),
                    _ => outer.continues.push(ops),
                }
                self.skd.terminator(if kind == StopKind::Break { "break" } else { "continue" }, &[])?;
                Ok(Walked { exits, ended: true })
            }
            Some(StopKind::CaseEntry) => {
                Err("prism: switch fallthrough is not supported; end each case with break".to_string())
            }
        }
    }

    fn finish_loop_head(&mut self, head_phis: &[u32], continues: &[Vec<Operand>]) -> Result<(), String> {
        for (i, edge) in continues.iter().enumerate() {
            for (leaf, phi) in head_phis.iter().enumerate() {
                let Some(op) = edge.get(leaf) else {
                    return Err("prism: continue arity mismatch".to_string());
                };
                self.skd.phi_patch(*phi, i as u32 + 1, *op)?;
            }
        }
        Ok(())
    }

    /// Values defined inside the loop (result insts and non-header
    /// block params) and used by reachable blocks outside it, in
    /// first-use order. Header params are carried separately.
    fn loop_live_after(&self, header: Block, loop_set: &HashSet<Block>) -> Vec<Value> {
        let header_params: HashSet<Value> = self.func.blocks[header].params.iter().copied().collect();
        let mut defs: HashSet<Value> = HashSet::new();
        for block in loop_set {
            for param in &self.func.blocks[*block].params {
                if !header_params.contains(param) {
                    defs.insert(*param);
                }
            }
            for inst in &self.func.blocks[*block].insts {
                if let Some(result) = self.func.insts[*inst].result {
                    defs.insert(result);
                }
            }
        }
        let reachable = self.func.reachable_blocks();
        let mut out: Vec<Value> = Vec::new();
        let mut seen: HashSet<Value> = HashSet::new();
        let mut consider = |v: Value, out: &mut Vec<Value>| {
            if defs.contains(&v) && seen.insert(v) {
                out.push(v);
            }
        };
        for (index, block) in self.func.blocks.iter().enumerate() {
            if loop_set.contains(&Block::from_usize(index)) || !reachable[index] {
                continue;
            }
            for inst in &block.insts {
                self.func.insts[*inst].kind.for_each_operand(&mut |v| consider(v, &mut out));
            }
            if let Some(term) = &block.term {
                term.for_each_operand(&mut |v| consider(v, &mut out));
            }
        }
        out
    }

    fn count_continues(&self, header: Block, loop_set: &HashSet<Block>) -> usize {
        let mut count = 0usize;
        for block in loop_set {
            let Some(term) = &self.func.blocks[*block].term else { continue };
            match term {
                Terminator::Br { dest, .. } => {
                    if *dest == header {
                        count += 1;
                    }
                }
                Terminator::CondBr { then_block, else_block, .. } => {
                    if then_block == else_block {
                        if *then_block == header {
                            count += 1;
                        }
                    } else {
                        if *then_block == header {
                            count += 1;
                        }
                        if *else_block == header {
                            count += 1;
                        }
                    }
                }
                Terminator::Switch { cases, default, .. } => {
                    for (_, t) in cases {
                        if *t == header {
                            count += 1;
                        }
                    }
                    if *default == header {
                        count += 1;
                    }
                }
                _ => {}
            }
        }
        count
    }

    // -- switch -------------------------------------------------------------

    fn switch_chain(
        &mut self,
        scrut: Operand,
        scrut_ty: &MirTy,
        cases: &[(i128, Block)],
        default: Block,
        env: &mut Env,
        stops: &HashMap<Block, StopKind>,
        join: Option<Block>,
    ) -> Result<(Walked, Option<Vec<Operand>>), String> {
        let Some(((value, target), rest)) = cases.split_first() else {
            let mut own_stops = stops.clone();
            own_stops.remove(&default);
            let mut default_env = env.clone();
            // Default block params are empty in MIR switch form.
            let walked = self.walk(default, &mut default_env, &own_stops)?;
            let mut exits = walked.exits;
            let ended = walked.ended;
            let edge = match join {
                Some(j) => take_single(&mut exits, j)?,
                None => None,
            };
            return Ok((Walked { exits, ended }, edge));
        };
        let scrut_t = self.types.mir_ty(&mut self.skd, scrut_ty, false)?;
        let lit = self.skd.literal(scrut_t, *value as u64);
        let named = self.skd.named_type(scrut_t)?;
        let b32 = self.skd.scalar("bool", 32)?;
        let cond = self.skd.build("ieq", b32, &[named, scrut, lit])?;
        let then_id = self.skd.build_if(cond)?;

        let mut own_stops = stops.clone();
        own_stops.remove(target);
        let mut then_env = env.clone();
        let then_walk = self.arm(then_id, *target, &mut then_env, &own_stops)?;

        // Rest of the chain lives in the else frame.
        self.skd.block_begin(then_id + 1)?;
        let (else_walk, else_edge) = self.switch_chain(
            scrut,
            scrut_ty,
            rest,
            default,
            env,
            stops,
            join,
        )?;
        if !else_walk.ended {
            self.skd.terminator("yield", &[])?;
        }
        self.skd.block_end()?;

        let mut exits = else_walk.exits;
        let mut then_exits = then_walk.0.exits;
        let then_edge = match join {
            Some(j) => take_single(&mut then_exits, j)?,
            None => None,
        };
        merge_exits(&mut exits, then_exits);
        let edge = match join {
            Some(j) if then_edge.is_some() || else_edge.is_some() => {
                Some(self.make_phis(j, then_edge.clone(), else_edge.clone())?)
            }
            _ => None,
        };
        let ended = then_walk.0.ended && else_walk.ended && edge.is_none();
        Ok((Walked { exits, ended }, edge))
    }

    // -- graph helpers ------------------------------------------------------

    fn branch_join(&self, branch: Block, targets: &[Block], stops: &HashMap<Block, StopKind>) -> Option<Block> {
        let reachable = self.func.reachable_blocks();
        let mut common: Option<HashSet<Block>> = None;
        for target in targets {
            let reach = self.reach_restricted(*target, stops, &reachable);
            common = Some(match common {
                None => reach,
                Some(prev) => prev.intersection(&reach).copied().collect(),
            });
        }
        let common = common?;
        let rpo = glcc_mir::passes::reverse_postorder(self.func, &reachable);
        let mut rpo_index = vec![usize::MAX; self.func.blocks.len()];
        for (i, &b) in rpo.iter().enumerate() {
            rpo_index[b.index()] = i;
        }
        let mut candidates: Vec<Block> = common
            .into_iter()
            .filter(|b| !stops.contains_key(b) && *b != branch)
            .collect();
        candidates.sort_by_key(|b| rpo_index[b.index()]);
        for (position, candidate) in candidates.iter().enumerate() {
            let reach = self.reach_restricted(*candidate, stops, &reachable);
            if candidates.iter().enumerate().all(|(other, b)| other == position || reach.contains(b)) {
                return Some(*candidate);
            }
        }
        None
    }

    fn reach_restricted(&self, start: Block, stops: &HashMap<Block, StopKind>, reachable: &[bool]) -> HashSet<Block> {
        let mut seen: HashSet<Block> = HashSet::new();
        let mut work = vec![start];
        seen.insert(start);
        while let Some(block) = work.pop() {
            if block != start && stops.contains_key(&block) {
                continue;
            }
            if let Some(term) = &self.func.blocks[block].term {
                for succ in term.successors() {
                    if reachable[succ.index()] && seen.insert(succ) {
                        work.push(succ);
                    }
                }
            }
        }
        seen
    }

    fn natural_loop(&self, header: Block) -> Vec<Block> {
        let mut work: Vec<Block> = self.dom.preds[header.index()]
            .iter()
            .copied()
            .filter(|&pred| self.dom.dominates(header, pred, self.func.entry))
            .collect();
        if work.is_empty() {
            return Vec::new();
        }
        let mut set = vec![header];
        let mut seen: HashSet<Block> = HashSet::new();
        seen.insert(header);
        while let Some(block) = work.pop() {
            if !seen.insert(block) {
                continue;
            }
            set.push(block);
            for &pred in &self.dom.preds[block.index()] {
                work.push(pred);
            }
        }
        set
    }

    // -- instructions ---------------------------------------------------------

    fn lower_inst(&mut self, inst: Inst, env: &mut Env) -> Result<(), String> {
        let data = self.func.insts[inst].clone();
        let Some(result) = data.result else {
            return match &data.kind {
                InstKind::Store { .. } => Err("prism: a store survived preparation".to_string()),
                _ => Ok(()),
            };
        };
        let kind = data.kind;
        let shape = match &kind {
            InstKind::ExtractValue { agg, index } => {
                match self.shape_of(*agg, env)? {
                    Shape::Agg(leaves) => leaves
                        .get(*index as usize)
                        .cloned()
                        .ok_or("prism: aggregate leaf out of range")?,
                    Shape::One(op) => {
                        let agg_ty = self.func.values[*agg].ty.clone();
                        let field_ty = match &agg_ty {
                            MirTy::Struct { fields, .. } => fields[*index as usize].clone(),
                            _ => return Err("prism: extract from a non-aggregate".to_string()),
                        };
                        let t = self.types.mir_ty(&mut self.skd, &field_ty, false)?;
                        let idx = self.lit_u32(*index as u64)?;
                        Shape::One(self.skd.build("extract", t, &[op, idx])?)
                    }
                    _ => return Err("prism: extract from a non-aggregate".to_string()),
                }
            }
            InstKind::InsertValue { agg, elem, index } => {
                let base = match env.get(agg).cloned() {
                    Some(base) => base,
                    None => {
                        let aty = self.func.values[*agg].ty.clone();
                        let mut leaves = Vec::new();
                        match &aty {
                            MirTy::Struct { fields, .. } => {
                                for f in fields {
                                    leaves.push(self.undef_shape(f)?);
                                }
                            }
                            _ => return Err("prism: insert into a non-aggregate".to_string()),
                        }
                        Shape::Agg(leaves)
                    }
                };
                match base {
                    Shape::Agg(mut leaves) => {
                        let elem_shape = self.shape_of(*elem, env)?;
                        let slot = leaves
                            .get_mut(*index as usize)
                            .ok_or("prism: aggregate leaf out of range")?;
                        *slot = elem_shape;
                        Shape::Agg(leaves)
                    }
                    Shape::One(op) => {
                        let elem_op = self.operand_of(*elem, env)?;
                        let agg_ty = self.func.values[*agg].ty.clone();
                        let t = self.types.mir_ty(&mut self.skd, &agg_ty, false)?;
                        let idx = self.lit_u32(*index as u64)?;
                        Shape::One(self.skd.build("insert", t, &[op, elem_op, idx])?)
                    }
                    _ => return Err("prism: insert into a non-aggregate".to_string()),
                }
            }
            InstKind::ExtractLane { vec, lane } => {
                let op = self.operand_of(*vec, env)?;
                let vec_ty = self.func.values[*vec].ty.clone();
                let elem_ty = match &vec_ty {
                    MirTy::Vector { elem, .. } => (**elem).clone(),
                    _ => return Err("prism: extract-lane from a non-vector".to_string()),
                };
                let t = self.types.mir_ty(&mut self.skd, &elem_ty, false)?;
                let idx = self.lit_u32(*lane as u64)?;
                Shape::One(self.skd.build("extract", t, &[op, idx])?)
            }
            InstKind::Load { addr, .. } => self.lower_load(*addr, env)?,
            InstKind::GlobalAddr { global } => Shape::Global(*global),
            InstKind::GetElementPtr { base, indices } => self.lower_gep(*base, indices, env)?,
            InstKind::SampleImage { image, coord } => {
                let op = self.lower_sample(*image, *coord, env)?;
                Shape::One(op)
            }
            InstKind::ShuffleVector { lhs, rhs, lanes } => {
                Shape::One(self.lower_shuffle(*lhs, *rhs, lanes, env)?)
            }
            InstKind::Splat(v) => {
                // Swizzle stores lower through a scalar-typed Splat
                // (the scalar being broadcast); pass it through.
                let op = self.operand_of(*v, env)?;
                let result_ty = self.func.values[result].ty.clone();
                match &result_ty {
                    MirTy::Vector { lanes, .. } => {
                        let t = self.types.mir_ty(&mut self.skd, &result_ty, false)?;
                        Shape::One(self.skd.build("construct", t, &vec![op; *lanes as usize])?)
                    }
                    _ => Shape::One(op),
                }
            }
            _ => Shape::One(self.lower_alu(&kind, result, env)?),
        };
        env.insert(result, shape);
        Ok(())
    }

    fn lower_gep(&mut self, base: Value, indices: &[GepIndex], env: &mut Env) -> Result<Shape, String> {
        match self.shape_of(base, env)? {
            Shape::Global(g) => {
                let mut path = Vec::new();
                for idx in indices {
                    path.push(match idx {
                        GepIndex::Field(i) => PathElem::Field(*i),
                        GepIndex::ConstIndex(i) => PathElem::Index(*i as u64),
                        GepIndex::Index(v) => PathElem::Dyn(*v),
                    });
                }
                Ok(Shape::Ptr { global: g, path })
            }
            Shape::Ptr { global, mut path } => {
                for idx in indices {
                    path.push(match idx {
                        GepIndex::Field(i) => PathElem::Field(*i),
                        GepIndex::ConstIndex(i) => PathElem::Index(*i as u64),
                        GepIndex::Index(v) => PathElem::Dyn(*v),
                    });
                }
                Ok(Shape::Ptr { global, path })
            }
            _ => Ok(Shape::Other),
        }
    }

    fn lower_load(&mut self, addr: Value, env: &mut Env) -> Result<Shape, String> {
        let (global, path) = match self.shape_of(addr, env)? {
            Shape::Ptr { global, path } => (global, path),
            Shape::Global(global) => (global, Vec::new()),
            _ => return Err("prism: load from a non-global address".to_string()),
        };
        let name = self.global_name(global);
        let object = self
            .interface
            .uniform_by_name(&name)
            .ok_or_else(|| format!("prism: load from '{name}', which is not a uniform"))?;
        let global_ty = self.module.globals[global].ty.clone();
        let (skd_id, _) = self.uniform_skds[object as usize];
        let ref_ty = self.types.mir_ty(&mut self.skd, &global_ty, true)?;
        let ref_t = self.skd.ref_ty(ref_ty, "constant")?;
        let gref = self.skd.build("global", ref_t, &[Operand::literal(skd_id)])?;
        let loaded_ty = self.types.mir_ty(&mut self.skd, &global_ty, true)?;
        let whole = self.skd.build("load", loaded_ty, &[gref])?;
        // Walk the path over the loaded aggregate.
        let mut current_ty = global_ty.clone();
        let mut current = whole;
        for step in &path {
            let (next_ty, index_op) = match step {
                PathElem::Field(i) => {
                    let fields = match &current_ty {
                        MirTy::Struct { fields, .. } => fields.clone(),
                        _ => return Err("prism: uniform field access into a non-struct".to_string()),
                    };
                    let idx = self.lit_u32(*i as u64)?;
                    (fields[*i as usize].clone(), idx)
                }
                PathElem::Index(i) => {
                    let elem = match &current_ty {
                        MirTy::Array { elem, .. } => (**elem).clone(),
                        _ => return Err("prism: uniform index into a non-array".to_string()),
                    };
                    let idx = self.lit_u32(*i)?;
                    (elem, idx)
                }
                PathElem::Dyn(v) => {
                    let elem = match &current_ty {
                        MirTy::Array { elem, .. } => (**elem).clone(),
                        _ => return Err("prism: dynamic uniform index into a non-array".to_string()),
                    };
                    let idx = self.operand_of(*v, env)?;
                    (elem, idx)
                }
            };
            let t = self.types.mir_ty(&mut self.skd, &next_ty, true)?;
            current = self.skd.build("extract", t, &[current, index_op])?;
            current_ty = next_ty;
        }
        self.shape_from_loaded(&current_ty, current)
    }

    /// A loaded value at `ty` as a shape: aggregates expand to
    /// per-leaf extracts, scalars/vectors stay whole.
    fn shape_from_loaded(&mut self, ty: &MirTy, op: Operand) -> Result<Shape, String> {
        match ty {
            MirTy::Struct { fields, .. } => {
                let mut leaves = Vec::new();
                for (i, f) in fields.iter().enumerate() {
                    let idx = self.lit_u32(i as u64)?;
                    let t = self.types.mir_ty(&mut self.skd, f, true)?;
                    let one = self.skd.build("extract", t, &[op, idx])?;
                    leaves.push(self.shape_from_loaded(f, one)?);
                }
                Ok(Shape::Agg(leaves))
            }
            MirTy::Array { elem, len } => {
                if *len > 4096 {
                    return Err("prism: uniform array too large".to_string());
                }
                let mut leaves = Vec::new();
                for i in 0..*len {
                    let idx = self.lit_u32(i)?;
                    let t = self.types.mir_ty(&mut self.skd, elem, true)?;
                    let one = self.skd.build("extract", t, &[op, idx])?;
                    leaves.push(self.shape_from_loaded(elem, one)?);
                }
                Ok(Shape::Agg(leaves))
            }
            _ => Ok(Shape::One(op)),
        }
    }

    fn sampler_of(&mut self, image: Value, env: &mut Env) -> Result<u32, String> {
        let global = match self.shape_of(image, env)? {
            Shape::Global(g) => g,
            Shape::Ptr { global, ref path } if path.is_empty() => global,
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

    fn lower_sample(&mut self, image: Value, coord: Value, env: &mut Env) -> Result<Operand, String> {
        let sampler = self.sampler_of(image, env)?;
        let (tex_id, samp_id, sampled_ty) = self.sampler_skds[sampler as usize];
        let f32_e = self.skd.scalar("float", 32)?;
        let tex_ty = self.skd.image(f32_e, 2, "texture")?;
        let tex = self.skd.build("global", tex_ty, &[Operand::literal(tex_id)])?;
        let sampler_ty = self.skd.sampler();
        let samp = self.skd.build("global", sampler_ty, &[Operand::literal(samp_id)])?;
        let sampled = self.skd.build("sampled", sampled_ty, &[tex, samp])?;
        let coord_op = self.operand_of(coord, env)?;
        let f32_ty = self.skd.scalar("float", 32)?;
        let vec4 = self.skd.vector(f32_ty, 4)?;
        match self.interface.stage {
            Stage::Fragment => {
                let mask = Operand::literal(0);
                self.skd.build("sample", vec4, &[sampled, coord_op, mask])
            }
            Stage::Vertex => {
                let mask = Operand::literal(2);
                let lod = self.skd.literal(f32_ty, 0);
                self.skd.build("samplelod", vec4, &[sampled, coord_op, mask, lod])
            }
        }
    }

    fn lower_shuffle(
        &mut self,
        lhs: Value,
        rhs: Value,
        lanes: &[u8],
        env: &mut Env,
    ) -> Result<Operand, String> {
        let lhs_op = self.operand_of(lhs, env)?;
        let lhs_ty = self.func.values[lhs].ty.clone();
        let (elem_ty, lhs_lanes) = match &lhs_ty {
            MirTy::Vector { elem, lanes } => ((**elem).clone(), *lanes),
            _ => return Err("prism: shuffle of a non-vector".to_string()),
        };
        let rhs_ty = self.func.values[rhs].ty.clone();
        let rhs_is_scalar = !matches!(rhs_ty, MirTy::Vector { .. });
        let rhs_op = self.operand_of(rhs, env)?;
        let elem_t = self.types.mir_ty(&mut self.skd, &elem_ty, false)?;
        let mut ops: Vec<Operand> = Vec::with_capacity(lanes.len());
        for &lane in lanes {
            if (lane as u32) < lhs_lanes {
                let idx = self.lit_u32(lane as u64)?;
                ops.push(self.skd.build("extract", elem_t, &[lhs_op, idx])?);
            } else if rhs_is_scalar {
                ops.push(rhs_op);
            } else {
                let idx = self.lit_u32((lane as u32 - lhs_lanes) as u64)?;
                ops.push(self.skd.build("extract", elem_t, &[rhs_op, idx])?);
            }
        }
        let result_ty = MirTy::Vector {
            elem: Box::new(elem_ty),
            lanes: lanes.len() as u32,
        };
        let t = self.types.mir_ty(&mut self.skd, &result_ty, false)?;
        self.skd.build("construct", t, &ops)
    }

    fn lower_alu(&mut self, kind: &InstKind, result: Value, env: &mut Env) -> Result<Operand, String> {
        let result_ty = self.func.values[result].ty.clone();
        let rt = self.types.mir_ty(&mut self.skd, &result_ty, false)?;
        let two = |lw: &mut Self, a: Value, b: Value, env: &Env| -> Result<(Operand, Operand), String> {
            Ok((lw.operand_of(a, env)?, lw.operand_of(b, env)?))
        };
        match kind {
            InstKind::Add(a, b) => {
                let (x, y) = two(self, *a, *b, env)?;
                self.skd.build("iadd", rt, &[x, y])
            }
            InstKind::FAdd(a, b) => {
                let (x, y) = two(self, *a, *b, env)?;
                self.skd.build("fadd", rt, &[x, y])
            }
            InstKind::Sub(a, b) => {
                let (x, y) = two(self, *a, *b, env)?;
                self.skd.build("isub", rt, &[x, y])
            }
            InstKind::FSub(a, b) => {
                let (x, y) = two(self, *a, *b, env)?;
                self.skd.build("fsub", rt, &[x, y])
            }
            InstKind::Mul(a, b) => {
                let (x, y) = two(self, *a, *b, env)?;
                self.skd.build("imul", rt, &[x, y])
            }
            InstKind::FMul(a, b) => {
                let (x, y) = two(self, *a, *b, env)?;
                self.skd.build("fmul", rt, &[x, y])
            }
            InstKind::FDiv(a, b) => {
                let (x, y) = two(self, *a, *b, env)?;
                self.skd.build("fdiv", rt, &[x, y])
            }
            InstKind::Sdiv(a, b) => {
                let (x, y) = two(self, *a, *b, env)?;
                self.skd.build("idiv", rt, &[x, y])
            }
            InstKind::Udiv(a, b) => self.unsigned_binop("udiv", *a, *b, &result_ty, env),
            InstKind::Srem(a, b) => {
                let (x, y) = two(self, *a, *b, env)?;
                self.skd.build("irem", rt, &[x, y])
            }
            InstKind::Urem(a, b) => self.unsigned_binop("urem", *a, *b, &result_ty, env),
            InstKind::And(a, b) => self.int_binop("band", *a, *b, &result_ty, env),
            InstKind::Or(a, b) => self.int_binop("bor", *a, *b, &result_ty, env),
            InstKind::Xor(a, b) => self.int_binop("bxor", *a, *b, &result_ty, env),
            InstKind::Shl(a, b) => {
                let (x, y) = two(self, *a, *b, env)?;
                let y = self.convert_to_int32(y, &self.func.values[*b].ty.clone())?;
                self.skd.build("ishl", rt, &[x, y])
            }
            InstKind::LShr(a, b) => {
                let (x, y) = two(self, *a, *b, env)?;
                let amt = self.convert_to_int32(y, &self.func.values[*b].ty.clone())?;
                let a_ty = self.func.values[*a].ty.clone();
                let xu = self.to_unsigned(x, &a_ty)?;
                let ut = self.types.mir_ty_unsigned(&mut self.skd, &a_ty)?;
                let out = self.skd.build("ushr", ut, &[xu, amt])?;
                self.to_signed(out, &result_ty)
            }
            InstKind::AShr(a, b) => {
                let (x, y) = two(self, *a, *b, env)?;
                let y = self.convert_to_int32(y, &self.func.values[*b].ty.clone())?;
                self.skd.build("ishr", rt, &[x, y])
            }
            InstKind::Umulh(a, b) => self.unsigned_binop("umulhi", *a, *b, &result_ty, env),
            InstKind::Smulh(a, b) => {
                let (x, y) = two(self, *a, *b, env)?;
                self.skd.build("imulhi", rt, &[x, y])
            }
            InstKind::Neg(a) => {
                let x = self.operand_of(*a, env)?;
                self.skd.build("ineg", rt, &[x])
            }
            InstKind::FNeg(a) => {
                let x = self.operand_of(*a, env)?;
                self.skd.build("fneg", rt, &[x])
            }
            InstKind::Not(a) => {
                let x = self.operand_of(*a, env)?;
                let a_ty = self.func.values[*a].ty.clone();
                if types::is_bool_ty(&a_ty) {
                    let i32t = self.skd.scalar("sint", 32)?;
                    let b32 = self.skd.scalar("bool", 32)?;
                    let xi = self.skd.convert(x, rt, i32t)?;
                    let yi = self.skd.build("bnot", i32t, &[xi])?;
                    self.skd.convert(yi, i32t, b32)
                } else {
                    self.skd.build("bnot", rt, &[x])
                }
            }
            InstKind::Min { a, b } => {
                let (x, y) = two(self, *a, *b, env)?;
                let op = if types::is_float_ty(&result_ty) { "fmin" } else { "imin" };
                self.skd.build(op, rt, &[x, y])
            }
            InstKind::Max { a, b } => {
                let (x, y) = two(self, *a, *b, env)?;
                let op = if types::is_float_ty(&result_ty) { "fmax" } else { "imax" };
                self.skd.build(op, rt, &[x, y])
            }
            InstKind::Sqrt(a) => {
                let x = self.operand_of(*a, env)?;
                self.skd.build("fsqrt", rt, &[x])
            }
            InstKind::Floor(a) => {
                let x = self.operand_of(*a, env)?;
                self.skd.build("ffloor", rt, &[x])
            }
            InstKind::Ceil(a) => {
                let x = self.operand_of(*a, env)?;
                self.skd.build("fceil", rt, &[x])
            }
            InstKind::Clz(a) => {
                let x = self.operand_of(*a, env)?;
                self.skd.build("iclz", rt, &[x])
            }
            InstKind::Ctz(a) => {
                let x = self.operand_of(*a, env)?;
                self.skd.build("ictz", rt, &[x])
            }
            InstKind::Popcnt(a) => {
                let x = self.operand_of(*a, env)?;
                self.skd.build("bcount", rt, &[x])
            }
            InstKind::Bswap(a) => self.lower_bswap(*a, &result_ty, env),
            InstKind::Icmp { pred, lhs, rhs } => self.lower_icmp(*pred, *lhs, *rhs, &result_ty, env),
            InstKind::Fcmp { pred, lhs, rhs } => self.lower_fcmp(*pred, *lhs, *rhs, env),
            InstKind::Trunc(a) | InstKind::Sext(a) => {
                let x = self.operand_of(*a, env)?;
                let from = self.func.values[*a].ty.clone();
                let ft = self.types.mir_ty(&mut self.skd, &from, false)?;
                if ft == rt {
                    Ok(x)
                } else {
                    self.skd.convert(x, ft, rt)
                }
            }
            InstKind::Zext(a) => {
                let x = self.operand_of(*a, env)?;
                let from = self.func.values[*a].ty.clone();
                let ft = self.types.mir_ty(&mut self.skd, &from, false)?;
                if ft == rt {
                    return Ok(x);
                }
                // Zero extension: go through the unsigned twin so the
                // convert zero-extends instead of sign-extending.
                let ut = self.types.mir_ty_unsigned(&mut self.skd, &from)?;
                let xu = self.skd.convert(x, ft, ut)?;
                self.skd.convert(xu, ut, rt)
            }
            InstKind::Bitcast(a) => {
                let x = self.operand_of(*a, env)?;
                let from = self.func.values[*a].ty.clone();
                let ft = self.types.mir_ty(&mut self.skd, &from, false)?;
                let named = self.skd.named_type(ft)?;
                self.skd.build("bitcast", rt, &[named, x])
            }
            InstKind::SItoF(a) | InstKind::SFtoI(a) => {
                let x = self.operand_of(*a, env)?;
                let from = self.func.values[*a].ty.clone();
                let ft = self.types.mir_ty(&mut self.skd, &from, false)?;
                self.skd.convert(x, ft, rt)
            }
            InstKind::UItoF(a) => {
                let x = self.operand_of(*a, env)?;
                let from = self.func.values[*a].ty.clone();
                let ft = self.types.mir_ty(&mut self.skd, &from, false)?;
                let ut = self.types.mir_ty_unsigned(&mut self.skd, &from)?;
                let xu = self.skd.convert(x, ft, ut)?;
                self.skd.convert(xu, ut, rt)
            }
            InstKind::UFtoI(a) => {
                let x = self.operand_of(*a, env)?;
                let from = self.func.values[*a].ty.clone();
                let ft = self.types.mir_ty(&mut self.skd, &from, false)?;
                self.skd.convert(x, ft, rt)
            }
            InstKind::Fptrunc(a) | InstKind::Fpext(a) => {
                let x = self.operand_of(*a, env)?;
                let from = self.func.values[*a].ty.clone();
                let ft = self.types.mir_ty(&mut self.skd, &from, false)?;
                self.skd.convert(x, ft, rt)
            }
            InstKind::Select { cond, then_val, else_val } => {
                let c = self.operand_of(*cond, env)?;
                let result_ty = self.func.values[result].ty.clone();
                match &result_ty {
                    MirTy::Struct { .. } | MirTy::Array { .. } => {
                        let a = self.shape_of(*then_val, env)?;
                        let b = self.shape_of(*else_val, env)?;
                        let a_ops = self.flatten_shape(&a)?;
                        let b_ops = self.flatten_shape(&b)?;
                        let leaves = types::leaves_of(&result_ty)?;
                        let mut ops = Vec::new();
                        for (leaf, (x, y)) in leaves.iter().zip(a_ops.iter().zip(&b_ops)) {
                            let t = self.types.mir_ty(&mut self.skd, leaf, false)?;
                            ops.push(self.skd.build("select", t, &[c, *x, *y])?);
                        }
                        let shape = shape_from_leaves(&result_ty, ops)?;
                        let op = self.construct_value(&result_ty, &shape)?;
                        Ok(op)
                    }
                    _ => {
                        let a = self.operand_of(*then_val, env)?;
                        let b = self.operand_of(*else_val, env)?;
                        self.skd.build("select", rt, &[c, a, b])
                    }
                }
            }
            other => Err(format!(
                "prism: operation {} has no shokado form",
                glcc_mir::display::inst_str(self.func, other)
            )),
        }
    }

    fn to_unsigned(&mut self, x: Operand, ty: &MirTy) -> Result<Operand, String> {
        let ft = self.types.mir_ty(&mut self.skd, ty, false)?;
        let ut = self.types.mir_ty_unsigned(&mut self.skd, ty)?;
        if ft == ut {
            Ok(x)
        } else {
            self.skd.convert(x, ft, ut)
        }
    }

    fn to_signed(&mut self, x: Operand, ty: &MirTy) -> Result<Operand, String> {
        let ut = self.types.mir_ty_unsigned(&mut self.skd, ty)?;
        let ft = self.types.mir_ty(&mut self.skd, ty, false)?;
        if ft == ut {
            Ok(x)
        } else {
            self.skd.convert(x, ut, ft)
        }
    }

    fn unsigned_binop(&mut self, op: &str, a: Value, b: Value, result_ty: &MirTy, env: &mut Env) -> Result<Operand, String> {
        let x = self.operand_of(a, env)?;
        let y = self.operand_of(b, env)?;
        let aty = self.func.values[a].ty.clone();
        let xu = self.to_unsigned(x, &aty)?;
        let yu = self.to_unsigned(y, &aty)?;
        let ut = self.types.mir_ty_unsigned(&mut self.skd, result_ty)?;
        let out = self.skd.build(op, ut, &[xu, yu])?;
        self.to_signed(out, result_ty)
    }

    fn int_binop(&mut self, op: &str, a: Value, b: Value, result_ty: &MirTy, env: &mut Env) -> Result<Operand, String> {
        let x = self.operand_of(a, env)?;
        let y = self.operand_of(b, env)?;
        if types::is_bool_ty(&self.func.values[a].ty) {
            let i32t = self.skd.scalar("sint", 32)?;
            let b32 = self.skd.scalar("bool", 32)?;
            let bool_t = self.skd.scalar("bool", 32)?;
            let xi = self.skd.convert(x, bool_t, i32t)?;
            let yi = self.skd.convert(y, bool_t, i32t)?;
            let out = self.skd.build(op, i32t, &[xi, yi])?;
            return self.skd.convert(out, i32t, b32);
        }
        let rt = self.types.mir_ty(&mut self.skd, result_ty, false)?;
        self.skd.build(op, rt, &[x, y])
    }

    fn convert_to_int32(&mut self, x: Operand, ty: &MirTy) -> Result<Operand, String> {
        let ft = self.types.mir_ty(&mut self.skd, ty, false)?;
        let i32t = self.skd.scalar("sint", 32)?;
        if ft == i32t {
            Ok(x)
        } else {
            self.skd.convert(x, ft, i32t)
        }
    }

    fn lower_bswap(&mut self, a: Value, result_ty: &MirTy, env: &mut Env) -> Result<Operand, String> {
        let x = self.operand_of(a, env)?;
        let bits = match result_ty {
            MirTy::Int { bits } => *bits,
            _ => return Err("prism: bswap of a non-integer".to_string()),
        };
        if bits % 8 != 0 || bits == 0 || bits > 64 {
            return Err("prism: bswap of an odd-width integer".to_string());
        }
        let ut = self.types.mir_ty_unsigned(&mut self.skd, result_ty)?;
        let xu = self.to_unsigned(x, result_ty)?;
        let i32t = self.skd.scalar("sint", 32)?;
        let mut acc: Option<Operand> = None;
        let n = bits / 8;
        for i in 0..n {
            let src_shift = (n - 1 - i) * 8;
            let byte = if src_shift == 0 {
                xu
            } else {
                let amt = self.skd.number(i32t, src_shift as i64)?;
                self.skd.build("ushr", ut, &[xu, amt])?
            };
            let mask = self.skd.literal(ut, 0xff);
            let byte = self.skd.build("band", ut, &[byte, mask])?;
            let placed = if i == 0 {
                byte
            } else {
                let amt = self.skd.number(i32t, (i * 8) as i64)?;
                self.skd.build("ishl", ut, &[byte, amt])?
            };
            acc = Some(match acc {
                None => placed,
                Some(prev) => self.skd.build("bor", ut, &[prev, placed])?,
            });
        }
        let out = acc.ok_or_else(|| "prism: bswap of nothing".to_string())?;
        self.to_signed(out, result_ty)
    }

    fn lower_icmp(&mut self, pred: IcmpPred, lhs: Value, rhs: Value, result_ty: &MirTy, env: &mut Env) -> Result<Operand, String> {
        let lhs_ty = self.func.values[lhs].ty.clone();
        let x = self.operand_of(lhs, env)?;
        let y = self.operand_of(rhs, env)?;
        let unsigned = matches!(pred, IcmpPred::Ult | IcmpPred::Ule | IcmpPred::Ugt | IcmpPred::Uge);
        let op = match pred {
            IcmpPred::Eq => "ieq",
            IcmpPred::Ne => "ine",
            IcmpPred::Slt | IcmpPred::Ult => if unsigned { "ult" } else { "ilt" },
            IcmpPred::Sle | IcmpPred::Ule => if unsigned { "uleq" } else { "ileq" },
            IcmpPred::Sgt | IcmpPred::Ugt => if unsigned { "ugt" } else { "igt" },
            IcmpPred::Sge | IcmpPred::Uge => if unsigned { "ugeq" } else { "igeq" },
        };
        let (x, y, named_ty) = if unsigned {
            let ut = self.types.mir_ty_unsigned(&mut self.skd, &lhs_ty)?;
            (self.to_unsigned(x, &lhs_ty)?, self.to_unsigned(y, &lhs_ty)?, ut)
        } else if types::is_bool_ty(&lhs_ty) {
            let b32 = self.skd.scalar("bool", 32)?;
            let op = if matches!(pred, IcmpPred::Eq) { "beq" } else { "bne" };
            let named = self.skd.named_type(b32)?;
            return self.skd.build(op, b32, &[named, x, y]);
        } else {
            (x, y, self.types.mir_ty(&mut self.skd, &lhs_ty, false)?)
        };
        let b32 = self.skd.scalar("bool", 32)?;
        let result_t = if matches!(result_ty, MirTy::Vector { lanes, .. }) {
            let lanes = match result_ty {
                MirTy::Vector { lanes, .. } => *lanes,
                _ => unreachable!(),
            };
            self.skd.vector(b32, lanes)?
        } else {
            b32
        };
        let named = self.skd.named_type(named_ty)?;
        self.skd.build(op, result_t, &[named, x, y])
    }

    fn lower_fcmp(&mut self, pred: FcmpPred, lhs: Value, rhs: Value, env: &mut Env) -> Result<Operand, String> {
        let lhs_ty = self.func.values[lhs].ty.clone();
        let x = self.operand_of(lhs, env)?;
        let y = self.operand_of(rhs, env)?;
        let ft = self.types.mir_ty(&mut self.skd, &lhs_ty, false)?;
        let named = self.skd.named_type(ft)?;
        let b32 = self.skd.scalar("bool", 32)?;
        let result_t = if let MirTy::Vector { lanes, .. } = lhs_ty {
            self.skd.vector(b32, lanes)?
        } else {
            b32
        };
        match pred {
            FcmpPred::Eq => self.skd.build("feq", result_t, &[named, x, y]),
            FcmpPred::Ne => self.skd.build("fne", result_t, &[named, x, y]),
            FcmpPred::Lt => self.skd.build("flt", result_t, &[named, x, y]),
            FcmpPred::Le => self.skd.build("fleq", result_t, &[named, x, y]),
            FcmpPred::Gt => self.skd.build("fgt", result_t, &[named, x, y]),
            FcmpPred::Ge => self.skd.build("fgeq", result_t, &[named, x, y]),
            FcmpPred::Uno | FcmpPred::Ord => {
                let nx = self.skd.build("isnan", result_t, &[x])?;
                let ny = self.skd.build("isnan", result_t, &[y])?;
                let un = self.skd.build("lor", result_t, &[nx, ny])?;
                if matches!(pred, FcmpPred::Uno) {
                    Ok(un)
                } else {
                    self.skd.build("lnot", result_t, &[un])
                }
            }
        }
    }
}

fn leaf_ty_is_ptr(ty: &MirTy) -> bool {
    matches!(ty, MirTy::Ptr { .. })
}

fn shape_from_leaves(ty: &MirTy, mut ops: Vec<Operand>) -> Result<Shape, String> {
    fn build(ty: &MirTy, ops: &mut std::vec::IntoIter<Operand>) -> Result<Shape, String> {
        match ty {
            MirTy::Struct { fields, .. } => {
                let mut leaves = Vec::new();
                for f in fields {
                    leaves.push(build(f, ops)?);
                }
                Ok(Shape::Agg(leaves))
            }
            MirTy::Array { elem, len } => {
                let mut leaves = Vec::new();
                for _ in 0..*len {
                    leaves.push(build(elem, ops)?);
                }
                Ok(Shape::Agg(leaves))
            }
            _ => Ok(Shape::One(ops.next().ok_or("prism: leaf operand shortage")?)),
        }
    }
    let mut it = ops.into_iter();
    let shape = build(ty, &mut it)?;
    if it.next().is_some() {
        return Err("prism: leaf operand surplus".to_string());
    }
    Ok(shape)
}

fn merge_exits(into: &mut HashMap<Block, Vec<Vec<Operand>>>, from: HashMap<Block, Vec<Vec<Operand>>>) {
    for (block, entries) in from {
        into.entry(block).or_default().extend(entries);
    }
}

fn take_single(exits: &mut HashMap<Block, Vec<Vec<Operand>>>, block: Block) -> Result<Option<Vec<Operand>>, String> {
    match exits.remove(&block) {
        None => Ok(None),
        Some(mut entries) => {
            if entries.len() == 1 {
                Ok(entries.pop())
            } else {
                Err("prism: a join is reached by more than one edge from one arm".to_string())
            }
        }
    }
}
