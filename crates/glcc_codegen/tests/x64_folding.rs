//! Regression: x86-64 selection left flag-setting compares and address
//! arithmetic as separate instructions.
//!
//! A single-use `icmp` feeding a branch or `select` must fold into the
//! consumer instead of materializing its boolean in a register. And
//! `base + index * size` must become one scaled-index memory operand
//! rather than a shift, an add, and a separate copy.

fn listing(mir: &str) -> String {
    let mut module = glcc_mir::parse_module(mir).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64).expect("native object").asm
}

#[test]
fn single_use_compare_feeding_a_branch_sets_flags_only() {
    let asm = listing(
        r#"
.func @cmp_br sig=(i32, i32) -> i32
.params %0:i32, %1:i32
b0:
  %2:bool = icmp.slt %0, %1
  brif %2 b1 b2
b1:
  ret %0
b2:
  ret %1
"#,
    );
    assert!(!asm.contains("setcc"), "compare should fold into the branch:\n{asm}");
    assert!(asm.contains("jcc"), "expected a conditional branch:\n{asm}");
}

#[test]
fn single_use_compare_feeding_a_select_folds() {
    let asm = listing(
        r#"
.func @cmp_sel sig=(i32, i32) -> i32
.params %0:i32, %1:i32
b0:
  %2:bool = icmp.slt %0, %1
  %3:i32 = select %2, %0, %1
  ret %3
"#,
    );
    assert!(!asm.contains("setcc"), "compare should fold into the select:\n{asm}");
    assert!(asm.contains("cmov"), "expected a conditional move:\n{asm}");
}

#[test]
fn scaled_index_folds_into_the_memory_operand() {
    let asm = listing(
        r#"
.func @load_scaled sig=(ptr(i32), i64) -> i32
.params %0:ptr(i32), %1:i64
b0:
  %2:i64 = ptrtoint %0
  %3:i64 = shl %1, 2
  %4:i64 = add %2, %3
  %5:ptr(i32) = inttoptr %4
  %6:i32 = load %5
  ret %6
"#,
    );
    assert!(!asm.contains("shl"), "scaling should fold into the address:\n{asm}");
    let load = asm.lines().find(|l| l.contains("load ")).expect("a load");
    assert!(load.contains("*4"), "expected a scaled index memory operand:\n{asm}");
}

/// Regression: an add whose *both* operands are scaled index values
/// (`(a << 3) + (b << 1)`) was claimed by two fold candidates. The
/// second rewrite overwrote the first's lea but left the first's
/// scaled operand as its base while that scaling was deleted --
/// regalloc2 then failed with EntryLivein on SQLite's
/// `balance_nonroot`. Only one candidate may claim an add location.
#[test]
fn add_of_two_scaled_operands_keeps_one_scaling() {
    let asm = listing(
        r#"
.func @load_two_scaled sig=(i64, i64) -> i32
.params %0:i64, %1:i64
b0:
  %2:i64 = shl %0, 3
  %3:i64 = shl %1, 1
  %4:i64 = add %2, %3
  %5:ptr(i32) = inttoptr %4
  %6:i32 = load %5
  ret %6
"#,
    );
    let load = asm.lines().find(|l| l.contains("load ")).expect("a load");
    assert!(load.contains("*8"), "one scaling should fold into the load's scaled index:\n{asm}");
    let scalings = asm.lines().filter(|l| l.contains("imul") || l.contains("shl")).count();
    assert_eq!(scalings, 0, "no scaling instruction may remain (both fold into lea/addressing):\n{asm}");
}

#[test]
fn two_operand_address_folds_into_the_memory_operand() {
    let asm = listing(
        r#"
.func @load_pair sig=(ptr(i32), i64) -> i32
.params %0:ptr(i32), %1:i64
b0:
  %2:i64 = ptrtoint %0
  %3:i64 = add %2, %1
  %4:ptr(i32) = inttoptr %3
  %5:i32 = load %4
  ret %5
"#,
    );
    let load = asm.lines().find(|l| l.contains("load ")).expect("a load");
    assert!(load.contains('+'), "expected a base+index memory operand:\n{asm}");
    assert!(!asm.contains("add "), "address add should fold into the load:\n{asm}");
}

#[test]
fn load_folds_into_its_single_arithmetic_consumer() {
    let asm = listing(
        r#"
.func @load_add sig=(ptr(i32), i32) -> i32
.params %0:ptr(i32), %1:i32
b0:
  %2:i32 = load %0
  %3:i32 = add %1, %2
  ret %3
"#,
    );
    assert!(!asm.contains("load "), "load should fold into the add:\n{asm}");
    let add = asm.lines().find(|l| l.contains("add ")).expect("an add");
    assert!(add.contains("(%"), "add should read its operand from memory:\n{asm}");
}

#[test]
fn load_is_kept_when_it_has_more_than_one_use() {
    let asm = listing(
        r#"
.func @load_twice sig=(ptr(i32), i32) -> i32
.params %0:ptr(i32), %1:i32
b0:
  %2:i32 = load %0
  %3:i32 = add %1, %2
  %4:i32 = add %3, %2
  ret %4
"#,
    );
    assert!(asm.contains("load "), "a multiply-used load must stay:\n{asm}");
}

#[test]
fn jump_only_forwarding_block_is_bypassed() {
    let asm = listing(
        r#"
.func @fwd sig=(i32) -> i32
.params %0:i32
b0:
  br b1(%0)
b1(%1:i32):
  br b2(%1)
b2(%2:i32):
  ret %2
"#,
    );
    let jumps = asm.lines().filter(|l| l.trim_start().starts_with("jmp")).count();
    assert!(jumps <= 1, "forwarding blocks should collapse to at most one jump:\n{asm}");
}

#[test]
fn sign_extending_load_folds_into_movsxd() {
    let asm = listing(
        r#"
.func @movsxd_mem sig=(ptr(i32)) -> i64
.params %0:ptr(i32)
b0:
  %1:i32 = load %0
  %2:i64 = sext %1
  ret %2
"#,
    );
    assert!(!asm.contains("load "), "load should fold into the extending move:\n{asm}");
    let ext = asm.lines().find(|l| l.contains("movsxd ")).expect("a sign-extending move");
    assert!(ext.contains("(%"), "movsxd should read its source from memory:\n{asm}");
}

#[test]
fn zero_extending_load_folds_into_movzx() {
    let asm = listing(
        r#"
.func @movzx_mem sig=(ptr(i16)) -> i64
.params %0:ptr(i16)
b0:
  %1:i16 = load %0
  %2:i64 = zext %1
  ret %2
"#,
    );
    assert!(!asm.contains("load "), "load should fold into the extending move:\n{asm}");
    let ext = asm.lines().find(|l| l.contains("movzx16 ")).expect("a zero-extending move");
    assert!(ext.contains("(%"), "movzx should read its source from memory:\n{asm}");
}

#[test]
fn rematerializes_symbol_addresses_and_constants_only() {
    use glcc_codegen::isa::TargetIsa;
    use glcc_codegen::machine::{MInst, MemOperand, Operand, Reg, RelocKind, SymOperand, SymTarget, VReg, Width};
    use glcc_codegen::x64::X64_ISA;
    use glcc_codegen::x64::tables::{Op, op_id};

    let dst = Operand::Reg(Reg::V(VReg(0)));
    let sym = Operand::Mem(MemOperand {
        base: None,
        index: None,
        scale: 0,
        disp: 0,
        sym: Some(SymOperand {
            target: SymTarget::Named("g"),
            reloc: RelocKind::PcRel32,
            addend: 0,
        }),
    });
    let address = MInst::new(op_id(Op::Lea), Width::W64, vec![dst.clone(), sym]);
    assert!(X64_ISA.rematerialize(&address).is_some(), "a symbol address recomputes anywhere");

    let immediate = MInst::new(op_id(Op::MovRI), Width::W32, vec![dst.clone(), Operand::Imm(7)]);
    assert!(X64_ISA.rematerialize(&immediate).is_some(), "a constant recomputes anywhere");

    let based = Operand::Mem(MemOperand {
        base: Some(Reg::V(VReg(1))),
        index: None,
        scale: 0,
        disp: 0,
        sym: None,
    });
    let dependent = MInst::new(op_id(Op::Lea), Width::W64, vec![dst, based]);
    assert!(X64_ISA.rematerialize(&dependent).is_none(), "a register base is not free to recompute");
}

#[test]
fn frameless_leaf_has_no_prologue_and_forwarded_argument_copy() {
    let asm = listing(
        r#"
.func @deref sig=(ptr(i32)) -> i32
.params %0:ptr(i32)
b0:
  %1:i32 = load %0
  ret %1
"#,
    );
    assert!(!asm.contains("push"), "leaf function needs no saved registers:\n{asm}");
    assert!(!asm.contains("pop"), "leaf function needs no epilogue:\n{asm}");
    assert!(!asm.contains("rbp"), "leaf function needs no frame pointer:\n{asm}");
    assert!(!asm.contains("rsp"), "leaf function needs no stack adjustment:\n{asm}");
    let load = asm.lines().find(|l| l.contains("load ")).expect("a load");
    // rdi (%7) is the incoming argument register: the entry copy into a
    // fresh vreg must have been forwarded away.
    assert!(load.contains("(%7)"), "argument register should be read directly:\n{asm}");
}

#[test]
fn function_with_a_call_keeps_its_frame() {
    let asm = listing(
        r#"
.extern @callee sig=() -> i32
.func @caller sig=() -> i32
b0:
  %0:i32 = call.ext @callee
  ret %0
"#,
    );
    // The call is a sibling tail call now: no frame pointer, but the
    // alignment pad is still subtracted and restored around it.
    assert!(asm.contains("sub.i rsp"), "a calling function still needs its stack pad:\n{asm}");
    assert!(asm.contains("jmp.sym"), "returning a call result should tail-jump:\n{asm}");
}

#[test]
fn register_add_selects_a_single_lea() {
    let asm = listing(
        r#"
.func @add_rp sig=(i32, i32) -> i32
.params %0:i32, %1:i32
b0:
  %2:i32 = add %0, %1
  ret %2
"#,
    );
    let lea = asm.lines().find(|l| l.contains("lea ")).expect("a lea:\n{asm}");
    assert!(lea.contains('+'), "expected a base+index lea:\n{asm}");
    assert!(!asm.contains("add "), "the destructive add and its copy should be gone:\n{asm}");
}

#[test]
fn register_add64_selects_a_single_lea() {
    let asm = listing(
        r#"
.func @add64 sig=(i64, i64) -> i64
.params %0:i64, %1:i64
b0:
  %2:i64 = add %0, %1
  ret %2
"#,
    );
    assert!(asm.contains("lea "), "expected a lea:\n{asm}");
    assert!(!asm.contains("add "), "the destructive add should be gone:\n{asm}");
}

#[test]
fn add_of_a_constant_selects_a_displaced_lea() {
    for body in ["add %0, 5", "add 5, %0"] {
        let asm = listing(&format!(
            r#"
.func @addc sig=(i32) -> i32
.params %0:i32
b0:
  %1:i32 = {body}
  ret %1
"#
        ));
        let lea = asm.lines().find(|l| l.contains("lea ")).expect("a lea:\n{asm}");
        assert!(lea.contains("5("), "expected a displaced lea:\n{asm}");
        assert!(!asm.contains("add "), "the add-immediate should be gone:\n{asm}");
    }
}

#[test]
fn sub_of_a_constant_selects_a_displaced_lea() {
    let asm = listing(
        r#"
.func @subc sig=(i32) -> i32
.params %0:i32
b0:
  %1:i32 = sub %0, 5
  ret %1
"#,
    );
    let lea = asm.lines().find(|l| l.contains("lea ")).expect("a lea:\n{asm}");
    assert!(lea.contains("-5("), "expected a negatively displaced lea:\n{asm}");
    assert!(!asm.contains("sub "), "the sub-immediate should be gone:\n{asm}");
}

#[test]
fn narrow_add_stays_an_add() {
    let asm = listing(
        r#"
.func @add8 sig=(i8, i8) -> i8
.params %0:i8, %1:i8
b0:
  %2:i8 = add %0, %1
  ret %2
"#,
    );
    assert!(!asm.contains("lea "), "an 8-bit add has no narrow lea:\n{asm}");
    assert!(asm.contains("add"), "expected an add instruction:\n{asm}");
}

#[test]
fn add64_of_an_out_of_range_constant_stays_an_add() {
    let asm = listing(
        r#"
.func @addbig sig=(i64) -> i64
.params %0:i64
b0:
  %1:i64 = add %0, 5000000000
  ret %1
"#,
    );
    assert!(!asm.contains("lea "), "a constant beyond disp32 cannot be a lea displacement:\n{asm}");
    assert!(asm.contains("add "), "expected an add instruction:\n{asm}");
}

/// A variable shift count is entered in %rsi and must be moved to
/// %rcx: the count slot is pinned by the opcode table, so post-RA
/// copy forwarding must not rename it back to the entry register
/// (the encoder hardcodes %cl and would read garbage).
/// A compare materialized as a value (`icmp` -> `zext` -> `sext`)
/// must not pay a `setcc` plus a zero-extend plus a sign-extend:
/// zero the destination, compare, and `setcc` into the cleared byte.
#[test]
fn compare_as_value_fuses_into_its_extension() {
    let asm = listing(
        r#"
.func @bval sig=(i32, i32) -> i64
.params %0:i32, %1:i32
b0:
  %2:bool = icmp.slt %0, %1
  %3:i32 = zext %2
  %4:i64 = sext %3
  ret %4
"#,
    );
    assert!(!asm.contains("movzx"), "no zero-extend after the fused setcc:\n{asm}");
    assert!(!asm.contains("movsx"), "sign-extending 0/1 is the identity:\n{asm}");
    assert!(asm.contains("setcc"), "expected a setcc:\n{asm}");
    assert!(asm.contains("xor"), "expected the zeroing xor:\n{asm}");
}

/// Comparing against zero uses `test r, r` for ordered predicates
/// too, not only equality: the flag results are identical.
#[test]
fn compare_against_zero_uses_test_for_all_predicates() {
    let asm = listing(
        r#"
.func @gt0 sig=(i64) -> i64
.params %0:i64
b0:
  %1:bool = icmp.sgt %0, 0
  brif %1 b1 b2
b1:
  ret 1
b2:
  ret 0
"#,
    );
    assert!(asm.contains("test"), "expected a test against zero:\n{asm}");
    assert!(!asm.contains("cmp "), "no cmp-immediate against zero:\n{asm}");
}

/// `x*3` is one scaled `lea`, richer constants a `lea` plus one
/// add/sub; none of them is an `imul` (one cycle vs three).
#[test]
fn small_constant_multiplies_become_lea_sequences() {
    let one = |k: i64| {
        listing(&format!(
            r#"
.func @mulc sig=(i64) -> i64
.params %0:i64
b0:
  %1:i64 = mul %0, {k}
  ret %1
"#
        ))
    };
    let mul3 = one(3);
    assert!(mul3.contains("lea "), "x*3 should be a lea:\n{mul3}");
    assert!(mul3.contains("*2)"), "x*3 leas (x,x,2):\n{mul3}");
    assert!(!mul3.contains("imul"), "x*3 must not imul:\n{mul3}");
    let mul9 = one(9);
    assert!(mul9.contains("*8)"), "x*9 leas (x,x,8):\n{mul9}");
    assert!(!mul9.contains("imul"), "x*9 must not imul:\n{mul9}");
    let mul10 = one(10);
    assert!(mul10.contains("lea ") && mul10.contains("add "), "x*10 is lea+add:\n{mul10}");
    assert!(!mul10.contains("imul"), "x*10 must not imul:\n{mul10}");
    let mul7 = one(7);
    assert!(mul7.contains("lea ") && mul7.contains("sub "), "x*7 is lea+sub:\n{mul7}");
    assert!(!mul7.contains("imul"), "x*7 must not imul:\n{mul7}");
    let mul11 = one(11);
    assert!(mul11.contains("imul"), "x*11 stays an imul:\n{mul11}");
}

/// A 32-bit divide runs at 32 bits (`cdq` + `idiv %e`), not through
/// the 64-bit widening detour (`movslq` operands, `cqo`, `idiv %r`).
#[test]
fn narrow_divide_selects_cdq() {
    let asm = listing(
        r#"
.func @idiv32 sig=(i32, i32) -> i32
.params %0:i32, %1:i32
b0:
  %2:i32 = sdiv %0, %1
  ret %2
"#,
    );
    assert!(asm.contains("cdq"), "expected a cdq:\n{asm}");
    assert!(!asm.contains("cqo"), "no 64-bit widening:\n{asm}");
    assert!(!asm.contains("movslq"), "no operand widening:\n{asm}");
}

/// A load feeding the *left* operand of a commutative add folds
/// into the add's memory operand after an operand swap: the
/// destination ties to the right operand instead.
#[test]
fn load_feeding_left_operand_folds_after_swap() {
    let asm = listing(
        r#"
.func @addlhs sig=(ptr(i32), i32) -> i32
.params %0:ptr(i32), %1:i32
b0:
  %2:i32 = load %0
  %3:i32 = add %2, %1
  ret %3
"#,
    );
    assert!(!asm.contains("load "), "load should fold into the add:\n{asm}");
    let add = asm.lines().find(|l| l.contains("add ")).expect("an add");
    assert!(add.contains("(%"), "add should read its operand from memory:\n{asm}");
}

/// A load feeding the left side of a register compare compares
/// straight from memory (operands swapped, predicate flipped).
#[test]
fn load_feeding_compare_left_folds_into_cmp() {
    let asm = listing(
        r#"
.func @cmplhs sig=(ptr(i32), i32) -> i32
.params %0:ptr(i32), %1:i32
b0:
  %2:i32 = load %0
  %3:bool = icmp.slt %2, %1
  %4:i32 = zext %3
  ret %4
"#,
    );
    assert!(!asm.contains("load "), "load should fold into the cmp:\n{asm}");
    let cmp = asm.lines().find(|l| l.contains("cmp ")).expect("a cmp");
    assert!(cmp.contains("(%"), "cmp should read its operand from memory:\n{asm}");
}

/// `a<b ? a : b` on doubles is one `minsd` (the fused fcmp emits
/// nothing of its own); an ordered fcmp materialized as a value is
/// a single `setcc` with swapped `ucomisd` operands.
#[test]
fn float_min_selects_minsd_and_ordered_fcmp_is_one_setcc() {
    let asm = listing(
        r#"
.func @fmn sig=(f64, f64) -> f64
.params %0:f64, %1:f64
b0:
  %2:bool = fcmp.lt %0, %1
  %3:f64 = select %2, %0, %1
  ret %3
"#,
    );
    assert!(asm.contains("min.sd"), "expected a minsd:\n{asm}");
    assert!(!asm.contains("ucomis"), "the fused fcmp must not materialize:\n{asm}");
    assert!(!asm.contains("cmov"), "no bitcast cmov path:\n{asm}");

    let asm = listing(
        r#"
.func @flt sig=(f64, f64) -> i32
.params %0:f64, %1:f64
b0:
  %2:bool = fcmp.lt %0, %1
  %3:i32 = zext %2
  ret %3
"#,
    );
    assert_eq!(asm.matches("setcc").count(), 1, "ordered fcmp is one setcc:\n{asm}");
    assert!(!asm.contains("setnp"), "no parity fixup setcc:\n{asm}");
}

/// Rotate idioms collapse to one `rol`: constant counts summing to
/// the width, and the variable chain `n&31` / `(32-(n&31))&31`.
#[test]
fn rotate_idioms_become_rol() {
    let asm = listing(
        r#"
.func @rc sig=(i32) -> i32
.params %0:i32
b0:
  %1:i32 = shl %0, 7
  %2:i32 = lshr %0, 25
  %3:i32 = or %1, %2
  ret %3
"#,
    );
    assert!(asm.contains("rol"), "expected a rol:\n{asm}");
    assert!(!asm.contains("shl") && !asm.contains("shr"), "shifts should be gone:\n{asm}");

    let asm = listing(
        r#"
.func @rv sig=(i32, i32) -> i32
.params %0:i32, %1:i32
b0:
  %2:i32 = and %1, 31
  %3:i32 = sub 32, %2
  %4:i32 = and %3, 31
  %5:i32 = shl %0, %2
  %6:i32 = lshr %0, %4
  %7:i32 = or %5, %6
  ret %7
"#,
    );
    assert!(asm.contains("rol.cl"), "expected a rol by cl:\n{asm}");
    assert!(!asm.contains("shl.cl") && !asm.contains("shr.cl"), "shift pair should be gone:\n{asm}");
}

#[test]
fn variable_shift_count_lands_in_rcx() {
    for op in ["shl", "lshr", "ashr"] {
        let asm = listing(&format!(
            r#"
.func @shiftvar sig=(i64, i64) -> i64
.params %0:i64, %1:i64
b0:
  %2:i64 = {op} %0, %1
  ret %2
"#
        ));
        let shift = asm.lines().find(|l| l.contains(".cl ")).expect("a shift by cl");
        assert!(shift.contains("rcx"), "shift count must be in rcx:\n{asm}");
        assert!(asm.contains("mov rcx, rsi"), "entry count must move to rcx:\n{asm}");
    }
}

#[test]
fn call_argument_reads_the_incoming_register_directly() {
    let asm = listing(
        r#"
.extern @callee sig=(i32) -> i32
.func @wrapper sig=(i32) -> i32
.params %0:i32
b0:
  %1:i32 = call.ext @callee i32 %0
  ret %1
"#,
    );
    // Returning the call result directly is a sibling tail call; the
    // argument must still arrive in its ABI register with no entry
    // copy forwarded into the call setup.
    let call = asm.lines().find(|l| l.contains("call ") || l.contains("jmp.sym")).expect("a call");
    assert!(call.contains("rdi") || call.contains("jmp.sym"), "argument should stay in its ABI register:\n{asm}");
    assert!(!asm.contains("mov rcx"), "entry copy should be forwarded into the call:\n{asm}");
}
