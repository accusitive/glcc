//! Vector arms (`icmp`, `packed.*`, `splat`) whose result type is an
//! aggregate wrapper around the vector are slot-homed: `result_vreg`
//! materializes the slot address with a `lea`, so defining the SSE
//! instruction into that vreg defines it twice (regalloc2 rejects it)
//! and never writes the slot. The arms compute into a Vec temp and
//! store its 16 bytes into the result slot instead.
//!
//! The `packed.min.s` function is built programmatically because the
//! MIR text verifier requires packed results to have the operand
//! vector type; the translator builds wrapper-typed results directly.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

use glcc_mir as mir;

const MIR: &str = r#"
.func @cmpgt_agg sig=(ptr(i8), ptr(i8), ptr(struct<16>{0:v16xi8})) -> void
.params %0:ptr(i8), %1:ptr(i8), %2:ptr(struct<16>{0:v16xi8})
b0:
  %3:v16xi8 = load %0
  %4:v16xi8 = load %1
  %5:struct<16>{0:v16xi8} = icmp.sgt %3, %4
  store %2, %5
  ret

.func @splat_agg sig=(i8, ptr(struct<16>{0:v16xi8})) -> void
.params %0:i8, %1:ptr(struct<16>{0:v16xi8})
b0:
  %2:struct<16>{0:v16xi8} = splat %0
  store %1, %2
  ret
"#;

fn param(f: &mut mir::Function, block: mir::Block, ty: mir::Ty, index: u32) -> mir::Value {
    let v = f.values.push(mir::ValueData {
        ty,
        def: mir::Def::Param(block, index),
    });
    f.blocks[block].params.push(v);
    v
}

fn emit(f: &mut mir::Function, block: mir::Block, kind: mir::InstKind, ty: mir::Ty) -> mir::Value {
    let result = f.values.push(mir::ValueData {
        ty,
        def: mir::Def::Inst(mir::Inst::from_usize(f.insts.len())),
    });
    let inst = f.insts.push(mir::InstData {
        block,
        kind,
        result: Some(result),
        loc: None,
    });
    f.values[result].def = mir::Def::Inst(inst);
    f.blocks[block].insts.push(inst);
    result
}

fn emit_store(f: &mut mir::Function, block: mir::Block, addr: mir::Value, val: mir::Value) {
    let inst = f.insts.push(mir::InstData {
        block,
        kind: mir::InstKind::Store {
            addr,
            val,
            flags: mir::MemFlags::plain(),
        },
        result: None,
        loc: None,
    });
    f.blocks[block].insts.push(inst);
}

/// `min_agg`: `packed.min.s` (signed byte lanes) into an aggregate
/// wrapper result, stored through the out pointer.
fn min_module() -> mir::Module {
    let vec_ty = mir::Ty::vector(mir::Ty::int(8), 16);
    let wrapper_ty = mir::Ty::Struct {
        fields: vec![vec_ty.clone()],
        offsets: vec![0],
        size: 16,
    };
    let sig = mir::Signature::new(
        vec![mir::Ty::ptr(mir::Ty::int(8)), mir::Ty::ptr(mir::Ty::int(8)), mir::Ty::ptr(wrapper_ty.clone())],
        mir::Ty::Void,
    );
    let (mut f, entry) = mir::Function::new("min_agg", sig);
    let a_addr = param(&mut f, entry, mir::Ty::ptr(mir::Ty::int(8)), 0);
    let b_addr = param(&mut f, entry, mir::Ty::ptr(mir::Ty::int(8)), 1);
    let out_addr = param(&mut f, entry, mir::Ty::ptr(wrapper_ty.clone()), 2);
    let a = emit(&mut f, entry, mir::InstKind::Load { addr: a_addr, flags: mir::MemFlags::plain() }, vec_ty.clone());
    let b = emit(&mut f, entry, mir::InstKind::Load { addr: b_addr, flags: mir::MemFlags::plain() }, vec_ty.clone());
    let r = emit(
        &mut f,
        entry,
        mir::InstKind::PackedInt {
            op: mir::PackedIntOp::MinMax { min: true, signed: true },
            lhs: a,
            rhs: Some(b),
            imm: 0,
        },
        wrapper_ty,
    );
    emit_store(&mut f, entry, out_addr, r);
    f.blocks[entry].term = Some(mir::Terminator::Return { val: None });
    let mut module = mir::Module::new();
    module.push_func(f);
    module
}

#[test]
fn vector_to_aggregate_stores() {
    let mut module = glcc_mir::parse_module(MIR).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    let mut min_mod = min_module();
    glcc_mir::optimize_with(&mut min_mod, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    let out = glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64).expect("native object");
    let min_out = glcc_codegen::emit_module(&min_mod, glcc_codegen::Arch::X86_64).expect("native object");
    let dir = std::env::temp_dir().join("glcc-native-vector-agg");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("vagg.o"), &out.object).unwrap();
    std::fs::write(dir.join("minagg.o"), &min_out.object).unwrap();
    std::fs::write(
        dir.join("main.c"),
        "void cmpgt_agg(signed char *, signed char *, signed char *);\nvoid min_agg(signed char *, signed char *, signed char *);\nvoid splat_agg(signed char, signed char *);\nstatic signed char a[16] = {40, -5, 120, 0, 127, -128, 9, 9, 1, 2, 3, 4, 5, 6, 7, 8};\nstatic signed char b[16] = {30, 10, -100, 0, -1, 5, 9, -9, 8, 7, 6, 5, 4, 3, 2, 1};\nstatic signed char out_arr[16];\nint main(void) { int i; cmpgt_agg(a, b, out_arr); for (i = 0; i < 16; i++) if (out_arr[i] != (a[i] > b[i] ? -1 : 0)) return 1; min_agg(a, b, out_arr); for (i = 0; i < 16; i++) if (out_arr[i] != (a[i] < b[i] ? a[i] : b[i])) return 2; splat_agg(-7, out_arr); for (i = 0; i < 16; i++) if (out_arr[i] != -7) return 3; return 0; }\n",
    )
    .unwrap();
    let run = |cmd: &mut std::process::Command| {
        let out = cmd.output().expect("spawn");
        assert!(out.status.success(), "{cmd:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        out
    };
    run(std::process::Command::new("cc").arg("main.c").arg("vagg.o").arg("minagg.o").arg("-o").arg("vagg").current_dir(&dir));
    run(std::process::Command::new("./vagg").current_dir(&dir));
}
