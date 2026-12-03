//! Regression: slot-backed values (allocas, aggregates) are addresses, not
//! vregs defined at their defining instruction. EDG's MIR emitter places
//! allocas in nested blocks, and a use on a path that does not pass through
//! the defining block would reuse a vreg that does not dominate it; the
//! register allocator rejects that as an invalid SSA use. Rematerializing
//! the address per block makes every use legal (the slot lives for the whole
//! frame).

fn emit(mir: &str) {
    let mut module = glcc_mir::parse_module(mir).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig { vectorize: false });
    glcc_codegen::emit_module_with_debug(&module, glcc_codegen::Arch::X86_64, false).expect("native object");
}

#[test]
fn alloca_address_used_outside_its_defining_block() {
    emit(
        r#"
.extern @use_ptr sig=(ptr(i32)) -> void

.func @alloca_addr sig=(i32) -> void
.params %0:i32
b0:
  %1:bool = icmp.ne %0, 0
  brif %1 b1 b2
b1():
  %2:ptr(i32) = alloca i32
  call.ext @use_ptr ptr(i32) %2
  br b3
b2():
  call.ext @use_ptr ptr(i32) %2
  br b3
b3():
  ret
"#,
    );
}

#[test]
fn aggregate_address_used_in_sibling_blocks() {
    emit(
        r#"
.extern @use_ptr sig=(ptr(i32)) -> void

.func @agg_addr sig=(i32, ptr(struct<8>{0:i32,4:i32})) -> void
.params %0:i32, %1:ptr(struct<8>{0:i32,4:i32})
b0:
  %2:struct<8>{0:i32,4:i32} = load %1
  %3:ptr(i32) = alloca i32
  %4:bool = icmp.ne %0, 0
  brif %4 b1 b2
b1():
  memcpy %3, %2, len=8
  br b3
b2():
  memcpy %3, %2, len=8
  br b3
b3():
  ret
"#,
    );
}
