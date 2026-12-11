//! A function alias (`__attribute__((alias("target")))`) must name
//! the target definition in the same object, not a forwarder call:
//! when the target is weak and a strong definition of the target
//! wins the link, the alias still denotes the weak body (the
//! kernel's `crc32_be_base` -> weak generic `crc32_be` shape, where
//! the strong asm `crc32_be` branches back to the alias).

fn emit() -> Vec<u8> {
    let mut module = glcc_mir::parse_module(
        r#"
.func @dead local sig=() -> void
b0:
  ret

.func @foo weak sig=(i32) -> i32
.params %0:i32
b0:
  %1:i32 = add %0, %0
  ret %1

.func @foo_alias sig=(i32) -> i32
.params %0:i32
b0:
  %1:i32 = call @foo i32 %0
  ret %1
"#,
    )
    .expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    let target = module
        .funcs
        .iter_enumerated()
        .find(|(_, f)| f.name == "foo")
        .map(|(id, _)| id)
        .expect("target func");
    let alias = module
        .funcs
        .iter_enumerated()
        .find(|(_, f)| f.name == "foo_alias")
        .map(|(id, _)| id)
        .expect("alias func");
    module.funcs[alias].alias_of = Some(target);
    glcc_codegen::emit_module(&module, glcc_codegen::Arch::Aarch64).expect("native object").object
}

#[test]
fn alias_symbol_coincides_with_weak_target() {
    use object::read::{Object, ObjectSymbol};
    let object = emit();
    let file = object::File::parse(object.as_slice()).expect("object parses");
    let sym = |name: &str| {
        file.symbols()
            .find(|s| s.name() == Ok(name))
            .unwrap_or_else(|| panic!("{name} symbol"))
    };
    let foo = sym("foo");
    let alias = sym("foo_alias");
    assert!(foo.is_definition() && alias.is_definition(), "both names defined");
    assert_eq!(alias.address(), foo.address(), "alias denotes the target body");
}
