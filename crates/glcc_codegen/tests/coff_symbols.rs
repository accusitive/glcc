//! COFF objects only carry symbols the module actually uses. MSVC's
//! linker rejects an undefined symbol even when nothing relocates
//! against it, so a header that merely *declares* an extern object (tcl.h
//! declares `tclStubsPtr` unconditionally, and SQLite's amalgamation
//! includes it under `SQLITE_TEST`) must not put one in the object.

fn emit(mir: &str) -> Vec<u8> {
    let mut module = glcc_mir::parse_module(mir).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig { vectorize: false });
    glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64Win).expect("native COFF object").object
}

fn has_symbol(object: &[u8], name: &str) -> bool {
    use object::read::{Object, ObjectSymbol};
    let file = object::File::parse(object).expect("object parses");
    file.symbols().any(|symbol| symbol.name() == Ok(name))
}

#[test]
fn unused_extern_object_leaves_no_symbol() {
    let object = emit(
        r#"
.dataextern @tclStubsPtr ty=ptr(void)
.dataextern @tclPlatStubsPtr ty=ptr(void)

.func @f sig=() -> void
b0:
  ret
"#,
    );
    assert!(!has_symbol(&object, "tclStubsPtr"), "unused declaration must not be a symbol");
    assert!(!has_symbol(&object, "tclPlatStubsPtr"), "unused declaration must not be a symbol");
}

#[test]
fn orphaned_global_address_leaves_no_symbol() {
    // A pass can unlink an instruction from its block without removing it
    // from the arena; global renumbering skips those orphans, leaving a
    // stale `GlobalAddr`. It must not resurrect the extern's symbol.
    let mut module = glcc_mir::parse_module(
        r#"
.dataextern @tclStubsPtr ty=ptr(void)

.func @f sig=() -> void
b0:
  ret
"#,
    )
    .expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig { vectorize: false });

    let (global, _) = module.globals.iter_enumerated().next().expect("extern global");
    let func = module.funcs.iter_mut().next().expect("function");
    let (block, _) = func.blocks.iter_enumerated().next().expect("entry block");
    func.insts.push(glcc_mir::InstData {
        block,
        kind: glcc_mir::InstKind::GlobalAddr { global },
        result: None,
        loc: None,
    });

    let object = glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64Win).expect("native COFF object").object;
    assert!(!has_symbol(&object, "tclStubsPtr"), "orphaned GlobalAddr must not be a symbol");
}

#[test]
fn referenced_extern_object_stays_undefined() {
    let object = emit(
        r#"
.dataextern @counter ty=i32

.func @f sig=() -> i32
b0:
  %0:ptr(i32) = globaladdr @counter
  %1:i32 = load %0
  ret %1
"#,
    );
    use object::read::{Object, ObjectSymbol};
    let file = object::File::parse(object.as_slice()).expect("object parses");
    let symbol = file.symbols().find(|symbol| symbol.name() == Ok("counter")).expect("counter symbol");
    assert!(!symbol.is_definition(), "a declaration must not define storage");
}

#[test]
fn plain_win64_function_has_no_personality_symbol() {
    let object = emit(
        r#"
.func @f sig=(i32) -> i32
.params %0:i32
b0:
  %1:i32 = add %0, %0
  ret %1
"#,
    );
    assert!(!has_symbol(&object, "__gxx_personality_seh0"), "no EH means no personality reference");
}
