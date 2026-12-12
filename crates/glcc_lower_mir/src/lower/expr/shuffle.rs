use super::super::*;
use smallvec::SmallVec;

impl<'s, 'i> Lowerer<'s, 'i> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_shuffle(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        expr: &fe::check::CheckedExpr,
        args: &[fe::check::CheckedExpr],
        mir_ty: mir::Ty,
    ) -> mir::Value {
        // Lane i of the result: the mask lane selects within
        // `v0` below the lane count, within `v1` above it. The
        // selectors are runtime values, so both operands
        // materialize to slots and each lane loads through a
        // computed address.
        let (v0, v1, mask) = match args.len() {
            2 => (&args[0], None, &args[1]),
            3 => (&args[0], Some(&args[1]), &args[2]),
            _ => panic!("shuffle with two or three operands"),
        };
        let shape = self.vector_shape(&v0.ty);
        let elem_size = shape.elem_mir.size_bytes();
        let a_val = self.expr_value(module, func, frame, funcs, externs, globals, v0);
        let a_slot = self.alloca(func, frame, lower_ty(&v0.ty, self.sema, self.interner));
        self.store(func, frame, a_slot, a_val, false);
        let b_slot = match v1 {
            Some(v1) => {
                let b_val = self.expr_value(module, func, frame, funcs, externs, globals, v1);
                let b_slot = self.alloca(func, frame, lower_ty(&v1.ty, self.sema, self.interner));
                self.store(func, frame, b_slot, b_val, false);
                b_slot
            }
            None => a_slot,
        };
        let mask_val = self.expr_value(module, func, frame, funcs, externs, globals, mask);
        let lane_ty = shape.elem_mir.clone();
        let mask_elem = match lower_ty(&mask.ty, self.sema, self.interner) {
            mir::Ty::Vector { elem, .. } => *elem,
            _ => lane_ty.clone(),
        };
        let out_slot = self.alloca(func, frame, lower_ty(&expr.ty, self.sema, self.interner));
        // GCC takes mask indices modulo the total lane count of the
        // concatenation (the operand itself for the two-argument
        // form); unwrapped indices would form out-of-bounds
        // addresses for the unconditional lane loads below.
        let total_lanes = shape.lanes
            + match v1 {
                Some(v1) => self.vector_shape(&v1.ty).lanes,
                None => shape.lanes,
            };
        for lane in 0..shape.lanes {
            let sel = self.emit(func, frame, mir::InstKind::ExtractLane { vec: mask_val, lane: lane as u8 }, mask_elem.clone());
            let lanes_raw = self.emit(func, frame, mir::InstKind::Zext(sel), mir::Ty::int(64));
            let total = self.iconst(func, 64, i128::from(total_lanes));
            let lanes_i64 = self.emit(func, frame, mir::InstKind::Urem(lanes_raw, total), mir::Ty::int(64));
            let lane_count = self.iconst(func, 64, i128::from(shape.lanes));
            let in_v0 = self.emit(
                func,
                frame,
                mir::InstKind::Icmp {
                    pred: mir::IcmpPred::Ult,
                    lhs: lanes_i64,
                    rhs: lane_count,
                },
                mir::Ty::Bool,
            );
            let idx0 = lanes_i64;
            let sub = self.iconst(func, 64, i128::from(shape.lanes));
            let idx1 = self.emit(func, frame, mir::InstKind::Sub(lanes_i64, sub), mir::Ty::int(64));
            let addr0 = self.scaled_index_addr(func, frame, a_slot, idx0, &fe::parse::Ty::LongLong, elem_size, lane_ty.clone()).0;
            let addr1 = self.scaled_index_addr(func, frame, b_slot, idx1, &fe::parse::Ty::LongLong, elem_size, lane_ty.clone()).0;
            let from0 = self.load(func, frame, addr0, lane_ty.clone(), false);
            let from1 = self.load(func, frame, addr1, lane_ty.clone(), false);
            let val = self.emit(
                func,
                frame,
                mir::InstKind::Select {
                    cond: in_v0,
                    then_val: from0,
                    else_val: from1,
                },
                lane_ty.clone(),
            );
            let dst = self.iconst(func, 64, i128::from(lane));
            let out_addr = self.scaled_index_addr(func, frame, out_slot, dst, &fe::parse::Ty::LongLong, elem_size, lane_ty.clone()).0;
            self.store(func, frame, out_addr, val, false);
        }
        self.load(func, frame, out_slot, mir_ty, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_shuffle_vector(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        args: &[fe::check::CheckedExpr],
        indices: &[i128],
        mir_ty: mir::Ty,
    ) -> mir::Value {
        // Lane `i` takes the constant `indices[i]` of the
        // concatenated operands; `-1` and out-of-range are
        // undef. First-class shapes emit the MIR shuffle
        // directly (out-of-range lanes clamp to 0: the mask has
        // no undef encoding); bit-pun shapes ride byte-indexed
        // slot loads.
        let shape = self.vector_shape(&args[0].ty);
        if shape.first_class {
            let a_val = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
            let b_val = if args.len() > 1 {
                self.expr_value(module, func, frame, funcs, externs, globals, &args[1])
            } else {
                a_val
            };
            let total_lanes = shape.lanes * if args.len() > 1 { 2 } else { 1 };
            let lanes: SmallVec<[u8; 8]> = indices.iter().map(|i| if *i >= 0 && *i < i128::from(total_lanes) { *i as u8 } else { 0 }).collect();
            self.emit(func, frame, mir::InstKind::ShuffleVector { lhs: a_val, rhs: b_val, lanes }, mir_ty)
        } else {
            let elem_size = shape.elem_mir.size_bytes();
            let a_val = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
            let a_slot = self.alloca(func, frame, lower_ty(&args[0].ty, self.sema, self.interner));
            self.store(func, frame, a_slot, a_val, false);
            let b_slot = if args.len() > 1 {
                let b_val = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let b_slot = self.alloca(func, frame, lower_ty(&args[1].ty, self.sema, self.interner));
                self.store(func, frame, b_slot, b_val, false);
                b_slot
            } else {
                a_slot
            };
            let out_slot = self.alloca(func, frame, mir_ty.clone());
            let total_lanes = shape.lanes as u64 * if args.len() > 1 { 2 } else { 1 };
            for (lane, idx) in indices.iter().enumerate() {
                let val = if *idx >= 0 && (*idx as u64) < total_lanes {
                    let (slot, within) = if (*idx as u64) < shape.lanes as u64 {
                        (a_slot, *idx as u64)
                    } else {
                        (b_slot, *idx as u64 - shape.lanes as u64)
                    };
                    let sel = self.iconst(func, 64, within as i128);
                    let addr = self
                        .scaled_index_addr(func, frame, slot, sel, &fe::parse::Ty::LongLong, elem_size, shape.elem_mir.clone())
                        .0;
                    self.load(func, frame, addr, shape.elem_mir.clone(), false)
                } else {
                    self.undef_value(func, shape.elem_mir.clone())
                };
                let dst = self.iconst(func, 64, lane as i128);
                let out_addr = self
                    .scaled_index_addr(func, frame, out_slot, dst, &fe::parse::Ty::LongLong, elem_size, shape.elem_mir.clone())
                    .0;
                self.store(func, frame, out_addr, val, false);
            }
            self.load(func, frame, out_slot, mir_ty, false)
        }
    }
}
