//! Prism end-to-end tests: C shader sources through the whole
//! pipeline (parse + profile check → MIR → prep → shokado IR).
//! Shokado verifies every module inside `emit`, so a passing
//! compile here means the emitted IR is valid shokado IR.

use std::format;
use std::string::String;

use glcc_frontend as fe;

use crate::ShaderTarget;

/// One shader source through the pipeline to shokado IR text.
fn compile(src: &str) -> String {
    compile_target(src, ShaderTarget::Shokado)
}

fn compile_target(src: &str, target: ShaderTarget) -> String {
    let mut interner = fe::lexer::Interner::new();
    let arena = fe::bumpalo::Bump::new();
    let mut sema = fe::sema::Sema::with_target(fe::target::Target::native(), &arena);
    sema.lang = fe::lang::LangOpts {
        prism: true,
        ..Default::default()
    };
    let tokens = fe::lexer::Lexer::new(src, &mut interner).lex_all();
    let mut parser = fe::parse::Parser::new(src, tokens, sema.arena, &mut sema, &mut interner);
    let tu = parser.parse_translation_unit();
    let errors = sema.prism_validate(&tu, &interner);
    assert!(errors.is_empty(), "profile errors: {errors:?}");
    let module = glcc_lower_mir::lower_translation_unit(&sema, &interner, &tu);
    let bytes = crate::emit(&module, &sema, &interner, target).expect("emit");
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The prism.h surface a test shader needs (typedefs and builtins;
/// the driver stages the real header, tests inline the essentials).
const PRISM_PRELUDE: &str = r#"
typedef float float2 __attribute__((vector_size(8)));
typedef float float3 __attribute__((vector_size(12)));
typedef float float4 __attribute__((vector_size(16)));
typedef int int2 __attribute__((vector_size(8)));
typedef int int4 __attribute__((vector_size(16)));
typedef struct __prism_sampler2d { unsigned int __prism_opaque[2]; } sampler2D;
typedef struct { float4 c0, c1, c2, c3; } float4x4;
float4 tex2D(sampler2D s, float2 uv);
float2 splat2(float s);
float3 splat3(float s);
float4 splat4(float s);
float4 mul4x4(float4x4 m, float4 v);
float2 min2(float2 a, float2 b);
float2 max2(float2 a, float2 b);
float max(float a, float b);
#define mul(m, v) mul4x4(m, v)
"#;

#[test]
fn vertex_and_fragment() {
    let vs = r#"
struct VSIn  { [[prism::semantic(POSITION)]] float4 pos; [[prism::semantic(TEXCOORD0)]] float2 uv; };
struct VSOut { [[prism::semantic(POSITION)]] float4 pos; [[prism::semantic(TEXCOORD0)]] float2 uv; };
float4x4 mvp [[prism::uniform]];
[[prism::vertex]]
struct VSOut vs_main(struct VSIn i) {
    struct VSOut o;
    o.pos = mul4x4(mvp, i.pos);
    o.uv = i.uv;
    return o;
}
"#;
    let text = compile(&format!("{PRISM_PRELUDE}\n{vs}"));
    assert!(text.contains("@vs_main"), "{text}");
    assert!(text.contains("attribute"), "vertex inputs are attributes:\n{text}");
    assert!(text.contains("constant"), "uniform is a constant binding:\n{text}");

    let fs = r#"
struct FSIn  { [[prism::semantic(TEXCOORD0)]] float2 uv; };
struct FSOut { [[prism::semantic(COLOR0)]] float4 color; };
sampler2D diffuse;
float4 tint [[prism::uniform]];
[[prism::fragment]]
struct FSOut fs_main(struct FSIn i) {
    struct FSOut o;
    o.color = tex2D(diffuse, i.uv) * tint;
    return o;
}
"#;
    let text = compile(&format!("{PRISM_PRELUDE}\n{fs}"));
    assert!(text.contains("@fs_main"), "{text}");
    assert!(text.contains("sample"), "texture sample:\n{text}");
    assert!(text.contains("texture"), "texture binding:\n{text}");
    assert!(text.contains("sampled"), "combined sampled-image binding:\n{text}");
}

#[test]
fn loop_break_continue() {
    let src = r#"
struct FSIn  { [[prism::semantic(TEXCOORD0)]] float2 uv; };
struct FSOut { [[prism::semantic(COLOR0)]] float4 color; };
[[prism::fragment]]
struct FSOut fs_main(struct FSIn i) {
    struct FSOut o;
    float k = i.uv.x;
    for (int j = 0; j < 8; j = j + 1) {
        if (j == 2) { continue; }
        if (j == 5) { break; }
        k = k * 0.5f;
    }
    o.color = splat4(k);
    return o;
}
"#;
    let text = compile(&format!("{PRISM_PRELUDE}\n{src}"));
    assert!(text.contains("loop"), "{text}");
    assert!(text.contains("continue"), "{text}");
    assert!(text.contains("break"), "{text}");
    assert!(text.contains("phi"), "{text}");
}

/// A `do { } while` whose body starts at the entry block still
/// promotes its locals (the prep entry shim).
#[test]
fn do_while_at_entry() {
    let src = r#"
struct FSIn  { [[prism::semantic(TEXCOORD0)]] float2 uv; };
struct FSOut { [[prism::semantic(COLOR0)]] float4 color; };
[[prism::fragment]]
struct FSOut fs_main(struct FSIn i) {
    struct FSOut o;
    float k = 1.0f;
    do { k = k * 0.5f; } while (k > i.uv.x);
    o.color = splat4(k);
    return o;
}
"#;
    let text = compile(&format!("{PRISM_PRELUDE}\n{src}"));
    assert!(text.contains("loop"), "{text}");
    assert!(text.contains("continue"), "the latch continues:\n{text}");
    assert!(text.contains("break"), "the exit breaks:\n{text}");
}

/// Early return inside a branch.
#[test]
fn early_return() {
    let src = r#"
struct FSIn  { [[prism::semantic(TEXCOORD0)]] float2 uv; };
struct FSOut { [[prism::semantic(COLOR0)]] float4 color; };
[[prism::fragment]]
struct FSOut fs_main(struct FSIn i) {
    struct FSOut o;
    if (i.uv.x > 0.5f) {
        o.color = splat4(1.0f);
        return o;
    }
    o.color = splat4(0.0f);
    return o;
}
"#;
    let text = compile(&format!("{PRISM_PRELUDE}\n{src}"));
    assert_eq!(text.matches("return").count(), 2, "{text}");
}

/// A `switch` becomes a nested if chain with a join per level.
#[test]
fn switch_chain() {
    let src = r#"
struct FSIn  { [[prism::semantic(TEXCOORD0)]] float2 uv; };
struct FSOut { [[prism::semantic(COLOR0)]] float4 color; };
[[prism::fragment]]
struct FSOut fs_main(struct FSIn i) {
    struct FSOut o;
    int c = (int)(i.uv.x * 3.0f);
    float k = 0.0f;
    switch (c) {
        case 0: k = 0.25f; break;
        case 1: k = 0.5f; break;
        default: k = 0.75f; break;
    }
    o.color = splat4(k);
    return o;
}
"#;
    let text = compile(&format!("{PRISM_PRELUDE}\n{src}"));
    assert!(text.matches("if.thread").count() >= 2, "{text}");
    assert!(text.matches("phi").count() >= 2, "{text}");
}

/// Integer ops, conversions, and a nested loop.
#[test]
fn ints_and_nested_loops() {
    let src = r#"
struct FSIn  { [[prism::semantic(TEXCOORD0)]] float2 uv; };
struct FSOut { [[prism::semantic(COLOR0)]] float4 color; };
[[prism::fragment]]
struct FSOut fs_main(struct FSIn i) {
    struct FSOut o;
    int t = 0;
    for (int a = 0; a < 3; a = a + 1) {
        for (int b = 0; b < a; b = b + 1) {
            if ((a + b) % 2 == 0) { t += a * b + 1; }
        }
    }
    float k = (float)t * i.uv.x / 7.0f;
    o.color = splat4(k);
    return o;
}
"#;
    let text = compile(&format!("{PRISM_PRELUDE}\n{src}"));
    assert_eq!(text.matches("loop").count(), 2, "{text}");
}

/// SPIR-V through shokado's generator, and the bytecode image.
#[test]
fn spirv_and_image_outputs() {
    let src = r#"
struct FSIn  { [[prism::semantic(TEXCOORD0)]] float2 uv; };
struct FSOut { [[prism::semantic(COLOR0)]] float4 color; };
[[prism::fragment]]
struct FSOut fs_main(struct FSIn i) {
    struct FSOut o;
    o.color = splat4(i.uv.x + i.uv.y);
    return o;
}
"#;
    let full = format!("{PRISM_PRELUDE}\n{src}");
    let text = compile_target(&full, crate::ShaderTarget::Spirv);
    assert!(text.as_bytes().starts_with(b"\x03\x02\x23\x07"), "SPIR-V magic");
    let image = compile_target(&full, crate::ShaderTarget::Sbc);
    assert!(!image.is_empty());
}
