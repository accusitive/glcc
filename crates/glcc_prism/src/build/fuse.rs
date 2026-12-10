//! Instruction fusion: copy sinking, `mad`, and dot-product recovery.
//!
//! Single-use movs sink into their consumers' operand swizzles, a
//! single-use multiply feeding a float add/sub becomes `mad`, and
//! add-trees of lane products sharing two bases become `dp3`/`dp4` —
//! the shape `mul4x4`'s lowering spreads across the function.

use std::collections::{HashMap, HashSet};
use std::vec::Vec;

use smallvec::smallvec;

use crate::ir::{Alu, Body, Op, Program, RegTy, Src, Stmt, Swizzle, VReg};

/// One multiply term of a dot tree: ((left base, lane), (right base, lane)).
type LanePair = ((Base, u8), (Base, u8));

/// Fusion peepholes over the built program:
///
/// 1. sink single-use `mov`s into their consumer's operand (source
///    swizzles compose; shuffles and phi positions keep their
///    registers),
/// 2. dot-shaped add trees of lane products become `dp3`/`dp4` — the
///    exact shape `mul4x4`'s lowering spreads across the function,
/// 3. a multiply feeding a float add/sub becomes `mad` (the subtract
///    negates the addend).
pub(super) fn fuse(program: &mut Program) {
    sink_movs(program);
    let uses = count_uses(program);
    fuse_trees(program, &uses, FuseKind::Dot);
    let uses = count_uses(program);
    fuse_trees(program, &uses, FuseKind::Mad);
}

/// Rebuild a source with its negation flipped.
fn negate_src(src: Src) -> Src {
    match src {
        Src::VReg { v, swizzle, negate } => Src::VReg { v, swizzle, negate: !negate },
        Src::Input { input, swizzle, negate } => Src::Input { input, swizzle, negate: !negate },
        Src::Uniform {
            object,
            reg,
            swizzle,
            negate,
            rel,
        } => Src::Uniform {
            object,
            reg,
            swizzle,
            negate: !negate,
            rel,
        },
        Src::ConstF32(value) => Src::ConstF32(-value),
        Src::ConstI32(value) => Src::ConstI32(-value),
        Src::Undef => Src::Undef,
    }
}

/// One operand identity for dot-term matching: the base a lane reads
/// from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Base {
    V(VReg),
    Uniform(u32, u8),
    Input(u32),
}

fn src_base(src: &Src) -> Option<(Base, u8)> {
    match src {
        Src::VReg {
            v,
            swizzle: Some(lanes),
            negate: false,
        } if lanes.len() == 1 => Some((Base::V(*v), lanes[0])),
        Src::Uniform {
            object,
            reg,
            swizzle: Some(lanes),
            negate: false,
            rel: None,
        } if lanes.len() == 1 => Some((Base::Uniform(*object, *reg), lanes[0])),
        Src::Input {
            input,
            swizzle: Some(lanes),
            negate: false,
        } if lanes.len() == 1 => Some((Base::Input(*input), lanes[0])),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FuseKind {
    Dot,
    Mad,
}

fn fuse_trees(program: &mut Program, uses: &HashMap<VReg, u32>, kind: FuseKind) {
    fuse_body(&mut program.body, &program.regs, uses, kind);
}

fn fuse_body(body: &mut Body, regs: &[RegTy], uses: &HashMap<VReg, u32>, kind: FuseKind) {
    // Ops by dst within this straight-line region; dot/mad trees must
    // live in one.
    let mut by_dst: HashMap<VReg, usize> = HashMap::new();
    for (index, stmt) in body.stmts.iter().enumerate() {
        if let Stmt::Op(op) = stmt {
            by_dst.insert(op.dst, index);
        }
    }
    let mut consumed: Vec<VReg> = Vec::new();
    for index in (0..body.stmts.len()).rev() {
        let (is_sub, srcs) = match &body.stmts[index] {
            Stmt::Op(Op { kind: Alu::Add, srcs, .. }) => (false, srcs.clone()),
            Stmt::Op(Op { kind: Alu::Sub, srcs, .. }) => (true, srcs.clone()),
            _ => continue,
        };
        // Float-only shapes: both operands' register types are float.
        if !srcs.iter().all(|src| match src {
            Src::VReg { v, .. } => regs.get(v.0 as usize).is_some_and(|ty| ty.is_f32()),
            Src::ConstF32(_) | Src::Input { .. } | Src::Uniform { .. } => true,
            _ => false,
        }) {
            continue;
        }
        match kind {
            FuseKind::Dot => {
                if let Some((width, a, b, _terms)) = dot_tree(&body.stmts, &by_dst, uses, index) {
                    // Collect the tree's nodes before the rewrite
                    // replaces the root's sources.
                    let dead = tree_dsts(&body.stmts, &by_dst, uses, index);
                    let alu = if width == 4 { Alu::Dp4 } else { Alu::Dp3 };
                    let a = whole_src(a, width);
                    let b = whole_src(b, width);
                    if let Stmt::Op(op) = &mut body.stmts[index] {
                        op.kind = alu;
                        op.srcs = smallvec![a, b];
                    }
                    consumed.extend(dead);
                }
            }
            FuseKind::Mad => {
                let is_mul = |src: &Src| match src {
                    Src::VReg { v, .. } => by_dst.get(v).is_some_and(|&i| matches!(&body.stmts[i], Stmt::Op(Op { kind: Alu::Mul, .. }))) && uses.get(v).copied().unwrap_or(0) == 1,
                    _ => false,
                };
                let mul_sides: Vec<usize> = srcs.iter().enumerate().filter(|(_, src)| is_mul(src)).map(|(i, _)| i).collect();
                // Both sides multiply: a dot-tree fragment — leave it
                // (the dot pass already had its chance; fusing half a
                // dot would hide the shape).
                let mul_side = if mul_sides.len() == 1 { mul_sides[0] } else { usize::MAX };
                if mul_side != usize::MAX {
                    let side = mul_side;
                    let mul_index = match &srcs[side] {
                        Src::VReg { v, .. } => by_dst[v],
                        _ => unreachable!("matched above"),
                    };
                    let (a, b) = match &body.stmts[mul_index] {
                        Stmt::Op(Op { srcs: mul_srcs, .. }) => (mul_srcs[0].clone(), mul_srcs[1].clone()),
                        _ => unreachable!("matched above"),
                    };
                    let addend = srcs[1 - side].clone();
                    let addend = if is_sub { negate_src(addend) } else { addend };
                    if let Stmt::Op(op) = &mut body.stmts[index] {
                        op.kind = Alu::Mad;
                        op.srcs = smallvec![a, b, addend];
                    }
                    if let Stmt::Op(Op { dst, .. }) = &body.stmts[mul_index] {
                        consumed.push(*dst);
                    }
                }
            }
        }
    }
    if !consumed.is_empty() {
        let consumed: HashSet<VReg> = consumed.into_iter().collect();
        for stmt in body.stmts.iter_mut() {
            if let Stmt::Op(op) = stmt
                && consumed.contains(&op.dst)
            {
                // Marked for removal below; neutralize first so the
                // filter sees a stable shape.
                op.kind = Alu::Mov;
                op.srcs = smallvec![Src::Undef];
            }
        }
        // Remove consumed ops only when nothing else reads them (the
        // use counts guaranteed single use).
        let live: Vec<Stmt> = body
            .stmts
            .iter()
            .filter(|stmt| match stmt {
                Stmt::Op(Op { dst, kind: Alu::Mov, srcs }) if srcs.len() == 1 && matches!(srcs[0], Src::Undef) => !consumed.contains(dst),
                _ => true,
            })
            .cloned()
            .collect();
        body.stmts = live;
    }
    for stmt in &mut body.stmts {
        match stmt {
            Stmt::If { then, els, .. } => {
                fuse_body(then, regs, uses, kind);
                fuse_body(els, regs, uses, kind);
            }
            Stmt::Loop { body: inner, .. } => fuse_body(inner, regs, uses, kind),
            _ => {}
        }
    }
}

/// The whole-vector form of a dot operand: the base with an identity
/// swizzle over `width` lanes.
fn whole_src(base: Base, width: u8) -> Src {
    let swizzle = Some((0..width).collect::<Swizzle>());
    match base {
        Base::V(v) => Src::VReg { v, swizzle, negate: false },
        Base::Uniform(object, reg) => Src::Uniform {
            object,
            reg,
            swizzle,
            negate: false,
            rel: None,
        },
        Base::Input(input) => Src::Input { input, swizzle, negate: false },
    }
}

/// Flatten the add tree at `index` into its multiply terms; a dot
/// needs 3 or 4 single-use terms pairing the same two bases on
/// distinct lanes.
#[allow(clippy::type_complexity)]
fn dot_tree(stmts: &[Stmt], by_dst: &HashMap<VReg, usize>, uses: &HashMap<VReg, u32>, index: usize) -> Option<(u8, Base, Base, Vec<(u8, u8)>)> {
    let mut terms: Vec<LanePair> = Vec::new();
    if !collect_terms(stmts, by_dst, uses, index, &mut terms) {
        return None;
    }
    if terms.len() != 3 && terms.len() != 4 {
        return None;
    }
    // Canonical operand order per term, then require one common left
    // base and one common right base.
    let mut pairs = Vec::new();
    for ((a, la), (b, lb)) in terms {
        if a <= b {
            pairs.push(((a, la), (b, lb)));
        } else {
            pairs.push(((b, lb), (a, la)));
        }
    }
    let ((left, _), (right, _)) = pairs[0];
    let mut left_lanes = Vec::new();
    let mut right_lanes = Vec::new();
    for ((a, la), (b, lb)) in &pairs {
        if *a != left || *b != right {
            return None;
        }
        left_lanes.push(*la);
        right_lanes.push(*lb);
    }
    let width = pairs.len() as u8;
    for lanes in [&left_lanes, &right_lanes] {
        let mut sorted = lanes.clone();
        sorted.sort();
        if sorted.iter().enumerate().any(|(i, lane)| *lane != i as u8) || *lanes.iter().max().unwrap_or(&0) >= width {
            return None;
        }
    }
    Some((width, left, right, pairs.iter().map(|((_, la), (_, lb))| (*la, *lb)).collect()))
}

/// Recursively flatten an add tree into its multiply terms. Every
/// intermediate node must be single-use; leaves are single-use float
/// multiplies of one-lane sources.
fn collect_terms(stmts: &[Stmt], by_dst: &HashMap<VReg, usize>, uses: &HashMap<VReg, u32>, index: usize, terms: &mut Vec<LanePair>) -> bool {
    let (kind, srcs) = match &stmts[index] {
        Stmt::Op(Op { kind, srcs, .. }) => (kind, srcs),
        _ => return false,
    };
    match kind {
        Alu::Add => {
            for src in srcs {
                match src {
                    Src::VReg { v, .. } => {
                        let Some(&child) = by_dst.get(v) else { return false };
                        if uses.get(v).copied().unwrap_or(0) != 1 {
                            return false;
                        }
                        if !collect_terms(stmts, by_dst, uses, child, terms) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            true
        }
        Alu::Mul => {
            if srcs.len() != 2 {
                return false;
            }
            let (Some(a), Some(b)) = (src_base(&srcs[0]), src_base(&srcs[1])) else {
                return false;
            };
            // Each mul here was reached through a single-use edge, so
            // its dst has exactly that one use.
            terms.push((a, b));
            true
        }
        _ => false,
    }
}

/// The dsts a fused tree consumes: every intermediate add except the
/// root, plus every multiply.
fn tree_dsts(stmts: &[Stmt], by_dst: &HashMap<VReg, usize>, uses: &HashMap<VReg, u32>, index: usize) -> Vec<VReg> {
    let mut dsts = Vec::new();
    collect_dsts(stmts, by_dst, uses, index, &mut dsts, true);
    dsts
}

fn collect_dsts(stmts: &[Stmt], by_dst: &HashMap<VReg, usize>, uses: &HashMap<VReg, u32>, index: usize, dsts: &mut Vec<VReg>, root: bool) {
    let (kind, srcs, dst) = match &stmts[index] {
        Stmt::Op(Op { kind, srcs, dst, .. }) => (kind, srcs, *dst),
        _ => return,
    };
    match kind {
        Alu::Add => {
            if !root {
                dsts.push(dst);
            }
            for src in srcs {
                if let Src::VReg { v, .. } = src
                    && let Some(&child) = by_dst.get(v)
                    && uses.get(v).copied().unwrap_or(0) == 1
                {
                    collect_dsts(stmts, by_dst, uses, child, dsts, false);
                }
            }
        }
        Alu::Mul => dsts.push(dst),
        _ => {}
    }
}

/// Global VReg use counts (operand positions only; definitions do not
/// count).
fn count_uses(program: &Program) -> HashMap<VReg, u32> {
    let mut uses: HashMap<VReg, u32> = HashMap::new();
    fn count_src(src: &Src, uses: &mut HashMap<VReg, u32>) {
        match src {
            Src::VReg { v, .. } => *uses.entry(*v).or_insert(0) += 1,
            Src::Uniform { rel: Some(rel), .. } => {
                *uses.entry(*rel).or_insert(0) += 1;
            }
            _ => {}
        }
    }
    fn count_body(body: &Body, uses: &mut HashMap<VReg, u32>) {
        for stmt in &body.stmts {
            match stmt {
                Stmt::Op(op) => op.srcs.iter().for_each(|src| count_src(src, uses)),
                Stmt::Tex(tex) => count_src(&tex.coord, uses),
                Stmt::Setp(setp) => {
                    count_src(&setp.a, uses);
                    count_src(&setp.b, uses);
                }
                Stmt::If { pred, then, els, results } => {
                    *uses.entry(*pred).or_insert(0) += 1;
                    for (_, then_v, else_v) in results {
                        *uses.entry(*then_v).or_insert(0) += 1;
                        *uses.entry(*else_v).or_insert(0) += 1;
                    }
                    count_body(then, uses);
                    count_body(els, uses);
                }
                Stmt::Loop { carried, body: inner, results: _ } => {
                    for (_, init) in carried {
                        *uses.entry(*init).or_insert(0) += 1;
                    }
                    count_body(inner, uses);
                }
                Stmt::Break(args) | Stmt::Continue(args) => {
                    for arg in args {
                        *uses.entry(*arg).or_insert(0) += 1;
                    }
                }
                Stmt::Exit(args) => {
                    for arg in args {
                        *uses.entry(*arg).or_insert(0) += 1;
                    }
                }
            }
        }
    }
    count_body(&program.body, &mut uses);
    uses
}

/// Sink single-use `mov`s into operand positions. Shuffles keep their
/// sources (their lane indices assume the source's width), and phi
/// incoming values must stay registers.
fn sink_movs(program: &mut Program) {
    let uses = count_uses(program);
    sink_body(&mut program.body, &uses);
    // Drop movs whose single use was rewritten away (or that were
    // dead to begin with).
    let after = count_uses(program);
    let sunk = mov_dsts(&program.body)
        .into_iter()
        .filter(|dst| after.get(dst).copied().unwrap_or(0) == 0)
        .collect::<Vec<_>>();
    if !sunk.is_empty() {
        remove_movs(&mut program.body, &sunk);
    }
}

/// Every single-source `mov` destination in the program.
fn mov_dsts(body: &Body) -> Vec<VReg> {
    let mut dsts = Vec::new();
    for stmt in &body.stmts {
        match stmt {
            Stmt::Op(Op { dst, kind: Alu::Mov, srcs }) if srcs.len() == 1 => dsts.push(*dst),
            Stmt::If { then, els, .. } => {
                dsts.extend(mov_dsts(then));
                dsts.extend(mov_dsts(els));
            }
            Stmt::Loop { body: inner, .. } => dsts.extend(mov_dsts(inner)),
            _ => {}
        }
    }
    dsts
}

fn sink_body(body: &mut Body, uses: &HashMap<VReg, u32>) {
    // Single-use movs defined in this region.
    let mut movs: HashMap<VReg, Src> = HashMap::new();
    for stmt in &body.stmts {
        if let Stmt::Op(Op { dst, kind: Alu::Mov, srcs }) = stmt
            && srcs.len() == 1
            && uses.get(dst).copied().unwrap_or(0) == 1
        {
            movs.insert(*dst, srcs[0].clone());
        }
    }
    if !movs.is_empty() {
        rewrite_srcs(body, &movs);
    }
    for stmt in &mut body.stmts {
        match stmt {
            Stmt::If { then, els, .. } => {
                sink_body(then, uses);
                sink_body(els, uses);
            }
            Stmt::Loop { body: inner, .. } => sink_body(inner, uses),
            _ => {}
        }
    }
}

/// Rewrite operand positions of one region (and its nested regions'
/// operand positions are handled by their own sink pass — this pass
/// rewrites only the statements directly in `body`).
fn rewrite_srcs(body: &mut Body, movs: &HashMap<VReg, Src>) {
    let resolve = |src: &Src| -> Src {
        let Src::VReg { v, swizzle, negate } = src else { return src.clone() };
        let Some(def) = movs.get(v) else { return src.clone() };
        compose_src(def, swizzle.as_ref(), *negate)
    };
    for stmt in &mut body.stmts {
        match stmt {
            // Shuffles keep their sources: their lane indices assume
            // the sources' full widths.
            Stmt::Op(Op { kind: Alu::Shuffle { .. }, .. }) => {}
            Stmt::Op(op) => op.srcs = op.srcs.iter().map(&resolve).collect(),
            Stmt::Tex(tex) => tex.coord = resolve(&tex.coord),
            Stmt::Setp(setp) => {
                setp.a = resolve(&setp.a);
                setp.b = resolve(&setp.b);
            }
            _ => {}
        }
    }
}

/// Compose a sunk mov's source with the use site's swizzle and negate.
fn compose_src(def: &Src, swizzle: Option<&Swizzle>, negate: bool) -> Src {
    let composed_swizzle = |def_swizzle: &Option<Swizzle>| -> Option<Swizzle> {
        match (def_swizzle, swizzle) {
            (None, None) => None,
            (None, Some(use_swizzle)) => Some(use_swizzle.clone()),
            (Some(def_swizzle), None) => Some(def_swizzle.clone()),
            (Some(def_swizzle), Some(use_swizzle)) => Some(use_swizzle.iter().map(|&lane| def_swizzle[lane as usize]).collect()),
        }
    };
    match def {
        Src::VReg {
            v,
            swizzle: def_swizzle,
            negate: def_negate,
        } => Src::VReg {
            v: *v,
            swizzle: composed_swizzle(def_swizzle),
            negate: *def_negate ^ negate,
        },
        Src::Input {
            input,
            swizzle: def_swizzle,
            negate: def_negate,
        } => Src::Input {
            input: *input,
            swizzle: composed_swizzle(def_swizzle),
            negate: *def_negate ^ negate,
        },
        Src::Uniform {
            object,
            reg,
            swizzle: def_swizzle,
            negate: def_negate,
            rel,
        } => Src::Uniform {
            object: *object,
            reg: *reg,
            swizzle: composed_swizzle(def_swizzle),
            negate: *def_negate ^ negate,
            rel: *rel,
        },
        Src::ConstF32(value) => Src::ConstF32(if negate { -value } else { *value }),
        Src::ConstI32(value) => Src::ConstI32(if negate { -value } else { *value }),
        Src::Undef => Src::Undef,
    }
}

fn remove_movs(body: &mut Body, sunk: &[VReg]) {
    let sunk: HashSet<VReg> = sunk.iter().copied().collect();
    filter_body(body, &sunk);
}

fn filter_body(body: &mut Body, sunk: &HashSet<VReg>) {
    body.stmts.retain(|stmt| match stmt {
        Stmt::Op(Op { dst, kind: Alu::Mov, srcs }) => !(sunk.contains(dst) && srcs.len() == 1),
        _ => true,
    });
    for stmt in &mut body.stmts {
        match stmt {
            Stmt::If { then, els, .. } => {
                filter_body(then, sunk);
                filter_body(els, sunk);
            }
            Stmt::Loop { body: inner, .. } => filter_body(inner, sunk),
            _ => {}
        }
    }
}
