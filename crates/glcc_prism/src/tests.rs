//! PrismIR end-to-end tests: C shader sources through the whole
//! pipeline (parse + profile check → MIR → prep → PrismIR), the ISA
//! round trip, the fusion peepholes, and the interface tables.

use std::path::PathBuf;
use std::string::String;
use std::vec::Vec;

use glcc_frontend as fe;

use crate::ir::{Alu, Program, Stmt};
use crate::spirv::opcodes;

/// One shader source through the pipeline, returning the ISA text and
/// the built program.
fn compile(src: &str) -> (String, Program) {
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
    let mut module = glcc_lower_mir::lower_translation_unit(&sema, &interner, &tu);
    let _ = &mut module;
    let prepared = crate::prep::prepare(&module).expect("prep");
    let interface = crate::interface::build(&sema, &interner).expect("interface");
    let func = prepared.funcs.iter().find(|f| f.name == interface.entry).expect("entry lowered");
    let program = crate::build::build(&interface, &prepared, func).expect("build");
    crate::validate::validate(&program).expect("validate");
    let text = crate::isa::print(&program);
    (text, program)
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

const FRAG_SHADER: &str = r#"
struct FSIn  { [[prism::semantic(TEXCOORD0)]] float2 uv; };
struct FSOut { [[prism::semantic(COLOR0)]] float4 color; };
sampler2D tex;
float4 tint [[prism::uniform]];
[[prism::fragment]]
struct FSOut fs_main(struct FSIn i) {
    struct FSOut o;
    float4 t = tex2D(tex, i.uv);
    float k = 0.0f;
    for (int j = 0; j < 3; j = j + 1) {
        if (t.x > 0.5f) { k = k + t.y; } else { k = k - t.z; }
    }
    o.color = t * tint + splat4(k);
    return o;
}
"#;

const VS_SHADER: &str = r#"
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

fn strip_comments(text: &str) -> String {
    text.lines().filter(|line| !line.trim_start().starts_with(';')).collect::<Vec<_>>().join("\n")
}

/// print → parse → print is the identity (the golden format must
/// round-trip; canonicalization shows up as the first print changing).
#[test]
fn isa_round_trips() {
    for src in [FRAG_SHADER, VS_SHADER] {
        let text = compile(&format!("{PRISM_PRELUDE}\n{src}")).0;
        let parsed = crate::isa::parse(&text).expect("parse");
        let again = crate::isa::print(&parsed);
        assert_eq!(strip_comments(&text), strip_comments(&again), "round trip changed the text");
    }
}

/// mul4x4 lowers to one dp4 per output lane: the shared dot fusion the
/// plan requires.
#[test]
fn mul4x4_fuses_to_dp4() {
    let (_, program) = compile(&format!("{PRISM_PRELUDE}\n{VS_SHADER}"));
    let mut dps = 0;
    let mut stack = vec![&program.body];
    while let Some(body) = stack.pop() {
        for stmt in &body.stmts {
            match stmt {
                Stmt::Op(op) if matches!(op.kind, Alu::Dp4) => dps += 1,
                Stmt::If { then, els, .. } => {
                    stack.push(then);
                    stack.push(els);
                }
                Stmt::Loop { body: inner, .. } => stack.push(inner),
                _ => {}
            }
        }
    }
    assert_eq!(dps, 4, "four dp4 dots expected:\n{}", crate::isa::print(&program));
}

/// A loop with both `break` and `continue` keeps the carried registers
/// and the exit value distinct.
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
    let (text, program) = compile(&format!("{PRISM_PRELUDE}\n{src}"));
    // One loop; its body carries k and j and contains both controls.
    let mut loops = Vec::new();
    let mut stack = vec![&program.body];
    while let Some(body) = stack.pop() {
        for stmt in &body.stmts {
            if let Stmt::Loop { carried, body: inner, .. } = stmt {
                loops.push((carried.len(), inner.clone()));
            }
        }
    }
    assert_eq!(loops.len(), 1, "one loop:\n{text}");
    let (carried, inner) = &loops[0];
    assert_eq!(*carried, 2, "k and j are carried:\n{text}");
    // Two breaks: the `j == 5` break and the loop condition's exit.
    let counts = crate::build::test_controls(inner);
    assert_eq!(counts.0, 2, "breaks:\n{text}");
    assert_eq!(counts.1, 1, "one continue:\n{text}");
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
    let (text, program) = compile(&format!("{PRISM_PRELUDE}\n{src}"));
    let mut loops = 0;
    let mut stack = vec![&program.body];
    while let Some(body) = stack.pop() {
        for stmt in &body.stmts {
            match stmt {
                Stmt::Loop { .. } => loops += 1,
                Stmt::If { then, els, .. } => {
                    stack.push(then);
                    stack.push(els);
                }
                _ => {}
            }
        }
    }
    assert_eq!(loops, 1, "one loop:\n{text}");
    assert!(text.contains("continue"), "the latch continues:\n{text}");
    assert!(text.contains("break"), "the exit breaks:\n{text}");
    let _ = program;
}

/// Early return inside a branch: each exit carries the full output.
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
    let (_, program) = compile(&format!("{PRISM_PRELUDE}\n{src}"));
    let mut exits = 0;
    let mut stack = vec![&program.body];
    while let Some(body) = stack.pop() {
        for stmt in &body.stmts {
            match stmt {
                Stmt::Exit(_) => exits += 1,
                Stmt::If { then, els, .. } => {
                    stack.push(then);
                    stack.push(els);
                }
                _ => {}
            }
        }
    }
    assert_eq!(exits, 2, "both branches return:\n{}", crate::isa::print(&program));
}

/// A `switch` becomes a nested setp/if chain; every level must define
/// its own join registers (sharing them defined one twice).
#[test]
fn switch_chain_joins_are_distinct() {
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
    let (text, program) = compile(&format!("{PRISM_PRELUDE}\n{src}"));
    let mut joins = Vec::new();
    let mut stack = vec![&program.body];
    while let Some(body) = stack.pop() {
        for stmt in &body.stmts {
            match stmt {
                Stmt::If { then, els, results, .. } => {
                    joins.extend(results.iter().map(|(join, _, _)| *join));
                    stack.push(then);
                    stack.push(els);
                }
                Stmt::Loop { body: inner, .. } => stack.push(inner),
                _ => {}
            }
        }
    }
    assert_eq!(joins.len(), 2, "one join per chain level:\n{text}");
    let mut unique = joins.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), joins.len(), "join registers are redefined:\n{text}");
}

/// Uniform packing: float4x4 takes four consecutive c-registers,
/// scalars pack four per register in declaration order.
#[test]
fn uniform_creg_packing() {
    let src = r#"
struct VSIn  { [[prism::semantic(POSITION)]] float4 pos; };
struct VSOut { [[prism::semantic(POSITION)]] float4 pos; };
float4 a [[prism::uniform]];
float s [[prism::uniform]];
float t [[prism::uniform]];
float4 b [[prism::uniform]];
float u [[prism::uniform]];
float4x4 m [[prism::uniform]];
[[prism::vertex]]
struct VSOut vs_main(struct VSIn i) {
    struct VSOut o;
    o.pos = a * i.pos + splat4(s + t + u);
    return o;
}
"#;
    let mut interner = fe::lexer::Interner::new();
    let arena = fe::bumpalo::Bump::new();
    let mut sema = fe::sema::Sema::with_target(fe::target::Target::native(), &arena);
    sema.lang = fe::lang::LangOpts {
        prism: true,
        ..Default::default()
    };
    let text = format!("{PRISM_PRELUDE}\n{src}");
    let tokens = fe::lexer::Lexer::new(&text, &mut interner).lex_all();
    let mut parser = fe::parse::Parser::new(&text, tokens, sema.arena, &mut sema, &mut interner);
    let tu = parser.parse_translation_unit();
    assert!(sema.prism_validate(&tu, &interner).is_empty());
    let interface = crate::interface::build(&sema, &interner).expect("interface");
    let creg = |name: &str| interface.uniforms.iter().find(|u| u.name == name).map(|u| (u.creg, u.leaves.len()));
    assert_eq!(creg("a"), Some((0, 1)), "a takes c0");
    assert_eq!(creg("s"), Some((1, 1)), "s packs into c1");
    assert_eq!(creg("t"), Some((1, 1)), "t shares c1");
    assert_eq!(creg("b"), Some((2, 1)), "b takes c2 (vectors never share)");
    assert_eq!(creg("u"), Some((3, 1)), "u starts a fresh scalar register after b");
    assert_eq!(creg("m"), Some((4, 4)), "m takes c4..c7");
    assert_eq!(
        interface
            .uniforms
            .iter()
            .find(|u| u.name == "m")
            .unwrap()
            .leaves
            .iter()
            .map(|leaf| leaf.creg)
            .collect::<Vec<_>>(),
        vec![4, 5, 6, 7]
    );
}

/// std140 sizes for SPIR-V's UBO form: vec3 strides 16, arrays round
/// their element stride, structs round their size.
#[test]
fn uniform_std140_sizes() {
    assert_eq!(crate::interface::std140_size(&fe::parse::Ty::Float), 4);
    assert_eq!(
        crate::interface::std140_size(&fe::parse::Ty::Vector {
            elem: Box::new(fe::parse::Ty::Float),
            len: 3
        }),
        12
    );
    assert_eq!(
        crate::interface::std140_size(&fe::parse::Ty::Vector {
            elem: Box::new(fe::parse::Ty::Float),
            len: 4
        }),
        16
    );
    assert_eq!(
        crate::interface::std140_size(&fe::parse::Ty::Array {
            elem: Box::new(fe::parse::Ty::Float),
            bound: Some(fe::parse::ArrayBound::Fixed(4)),
            quals: Default::default(),
        }),
        64,
        "std140: array of scalars strides to 16"
    );
}

/// The golden outputs for the two sample shaders (the ISA is the
/// committed artifact; regenerate with GLCC_PRISM_UPDATE_GOLDENS=1).
#[test]
fn goldens() {
    for (name, src) in [("frag", FRAG_SHADER), ("vs", VS_SHADER)] {
        let text = compile(&format!("{PRISM_PRELUDE}\n{src}")).0;
        let golden = golden_path(name);
        if std::env::var_os("GLCC_PRISM_UPDATE_GOLDENS").is_some() {
            std::fs::write(&golden, &text).expect("write golden");
        }
        // Git may check the committed golden out with CRLF on Windows;
        // compare the logical text, not the checkout's line endings.
        let expected = std::fs::read_to_string(&golden).expect("golden file").replace("\r\n", "\n");
        assert_eq!(text, expected, "golden drift for {name}");
    }
}

/// A helper holding a uniform swizzle and a sample: prep force-inlines
/// it, so the inliner must remap the prism ops (it panicked on
/// shuffles and samples before), and the resulting shuffles over
/// inline uniform reads must validate against their leaf types.
#[test]
fn helper_with_uniform_swizzle_and_sample() {
    let prelude = r#"
float3 splat3(float s);
float max(float a, float b);
"#;
    let src = r#"
struct FSIn  { [[prism::semantic(NORMAL)]] float3 normal; };
struct FSOut { [[prism::semantic(COLOR0)]] float4 color; };
sampler2D tex;
float4 tint [[prism::uniform]];
float4 light [[prism::uniform]];

static float3 shade(float3 n) {
    float3 l = light.xyz;
    float ndl = l.x * n.x + l.y * n.y + l.z * n.z;
    float4 s = tex2D(tex, splat2(0.5f));
    return n * splat3(max(ndl, 0.0f)) + s.xyz;
}

[[prism::fragment]]
struct FSOut fs_main(struct FSIn i) {
    struct FSOut o;
    o.color = tint * splat4(shade(i.normal).x);
    return o;
}
"#;
    let (text, program) = compile(&format!("{PRISM_PRELUDE}\n{prelude}\n{src}"));
    assert!(text.contains("mul") || text.contains("mad"), "the shaded product survives:\n{text}");
    assert!(text.contains("sample"), "the helper's sample survives:\n{text}");
    assert!(text.contains("shuffle u1.c1"), "the uniform swizzle survives:\n{text}");
    let _ = program;
}

/// validate catches a loop whose continue carries the wrong arity.
#[test]
fn validate_catches_continue_arity() {
    let mut program = empty_program();
    let a = program.push_reg(crate::ir::RegTy::Scalar(crate::ir::Scalar::F32));
    let b = program.push_reg(crate::ir::RegTy::Scalar(crate::ir::Scalar::F32));
    let ia = program.push_reg(crate::ir::RegTy::Scalar(crate::ir::Scalar::F32));
    let ib = program.push_reg(crate::ir::RegTy::Scalar(crate::ir::Scalar::F32));
    program.body.stmts.push(Stmt::Loop {
        carried: vec![(a, ia), (b, ib)],
        body: {
            let mut body = crate::ir::Body::new();
            body.stmts.push(Stmt::Continue(vec![a].into()));
            body
        },
        results: vec![],
    });
    let error = crate::validate::validate(&program).expect_err("arity error");
    assert!(error.contains("continue carries 1 values, the loop carries 2"), "{error}");
}

/// The ISA name tables are one source for both directions: every
/// printable type and ALU mnemonic parses back to the same value.
#[test]
fn isa_name_tables_round_trip() {
    use crate::isa::tables::{ALU_NAMES, AluForm, TYPES, alu_from_text, alu_name, ty_from_text, ty_text};

    for (name, ty) in TYPES {
        assert_eq!(ty_from_text(name), Some(*ty), "type {name}");
        assert_eq!(ty_text(ty), *name, "type {name}");
    }
    for (name, kind) in ALU_NAMES {
        assert_eq!(alu_name(kind), Some(*name), "op {name}");
        match alu_from_text(name) {
            Some(AluForm::Fixed(parsed)) => assert_eq!(&parsed, kind, "op {name}"),
            _ => panic!("{name} did not parse as a fixed ALU form"),
        }
    }
    assert!(matches!(alu_from_text("shuffle"), Some(AluForm::Shuffle)));
    assert!(alu_from_text("cmp").is_none());
}

/// Comparison codes are shared by `cmp`/`setp` text and target
/// lowering; the inverse is its own inverse.
#[test]
fn comparison_codes_round_trip() {
    use crate::ir::CmpCode;

    for code in [CmpCode::Lt, CmpCode::Le, CmpCode::Gt, CmpCode::Ge, CmpCode::Eq, CmpCode::Ne] {
        assert_eq!(CmpCode::from_mnemonic(code.mnemonic()), Some(code));
        assert_ne!(code.invert(), code);
        assert_eq!(code.invert().invert(), code);
    }
}

/// The structurizer's control collector walks nested regions in source
/// order: an arm's breaks count before the loop nested inside it.
#[test]
fn structurizer_counts_nested_controls() {
    use crate::ir::{Body, VReg};

    let mut inner = Body::new();
    inner.stmts.push(Stmt::Continue(vec![VReg(2)].into()));

    let mut then = Body::new();
    then.stmts.push(Stmt::Break(vec![VReg(0)].into()));
    then.stmts.push(Stmt::Loop {
        carried: vec![],
        body: inner,
        results: vec![],
    });

    let mut els = Body::new();
    els.stmts.push(Stmt::Continue(vec![VReg(1)].into()));

    let mut outer = Body::new();
    outer.stmts.push(Stmt::If {
        pred: VReg(3),
        then,
        els,
        results: vec![],
    });
    outer.stmts.push(Stmt::Break(vec![VReg(4)].into()));

    assert_eq!(crate::build::test_controls(&outer), (2, 2));
}

// ---------------------------------------------------------------------
// SPIR-V

fn spirv_words(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|chunk| u32::from_le_bytes(*chunk)).collect()
}

/// Byte offsets (in words) of every instruction with `opcode`.
fn spirv_ops(words: &[u32], opcode: u32) -> Vec<usize> {
    let mut offsets = Vec::new();
    let mut position = 5;
    while position < words.len() {
        let word = words[position];
        let count = (word >> 16) as usize;
        assert!(count > 0, "zero word count at {position}");
        assert!(position + count <= words.len(), "instruction overruns the module");
        if word & 0xffff == opcode {
            offsets.push(position);
        }
        position += count;
    }
    offsets
}

fn spirv_count(words: &[u32], opcode: u32) -> usize {
    spirv_ops(words, opcode).len()
}

#[test]
fn spirv_fragment_module() {
    let (_, program) = compile(&format!("{PRISM_PRELUDE}\n{FRAG_SHADER}"));
    let bytes = crate::spirv::emit(&program).expect("spirv");
    let words = spirv_words(&bytes);
    assert_eq!(words[0], opcodes::MAGIC, "magic");
    assert_eq!(words[1], opcodes::VERSION, "SPIR-V 1.0");
    assert_eq!(words[4], opcodes::SCHEMA, "schema");
    assert!(words[3] > 1, "bound");

    let entries = spirv_ops(&words, opcodes::OP_ENTRY_POINT);
    assert_eq!(entries.len(), 1, "one entry point");
    assert_eq!(words[entries[0] + 1], opcodes::EXEC_FRAGMENT, "Fragment execution model");
    let interface = ((words[entries[0]] >> 16) as usize) - 5;
    assert_eq!(interface, 2, "one input and one output variable");

    assert!(spirv_count(&words, opcodes::OP_IMAGE_SAMPLE_IMPLICIT_LOD) >= 1, "fragment sample uses implicit LOD");
    assert!(spirv_count(&words, opcodes::OP_SELECTION_MERGE) >= 1, "OpSelectionMerge");
    assert!(spirv_count(&words, opcodes::OP_LOOP_MERGE) >= 1, "OpLoopMerge");
    assert!(spirv_count(&words, opcodes::OP_PHI) >= 2, "join and loop phis");
    assert_eq!(words.last().map(|word| word & 0xffff), Some(opcodes::OP_FUNCTION_END), "OpFunctionEnd");
}

#[test]
fn spirv_vertex_module() {
    let (_, program) = compile(&format!("{PRISM_PRELUDE}\n{VS_SHADER}"));
    let bytes = crate::spirv::emit(&program).expect("spirv");
    let words = spirv_words(&bytes);

    let entries = spirv_ops(&words, opcodes::OP_ENTRY_POINT);
    assert_eq!(words[entries[0] + 1], opcodes::EXEC_VERTEX, "Vertex execution model");
    assert_eq!(spirv_count(&words, opcodes::OP_DOT), 4, "four OpDot from mul4x4");

    // The output struct's POSITION is the Position builtin.
    let position_builtin = spirv_ops(&words, opcodes::OP_DECORATE)
        .into_iter()
        .any(|offset| words[offset + 2] == opcodes::DECOR_BUILT_IN && words[offset + 3] == opcodes::BUILTIN_POSITION);
    assert!(position_builtin, "OpDecorate ... BuiltIn Position");

    // The mvp UBO: four vec4 members at std140 offsets 0/16/32/48.
    let mut layouts = Vec::new();
    for offset in spirv_ops(&words, opcodes::OP_TYPE_STRUCT) {
        let count = (words[offset] >> 16) as usize;
        if count != 6 {
            continue; // opcode + result id + four vec4 members
        }
        let struct_id = words[offset + 1];
        let mut offsets = Vec::new();
        for member in 0..4u32 {
            let decoration = spirv_ops(&words, opcodes::OP_MEMBER_DECORATE)
                .into_iter()
                .find(|&d| words[d + 1] == struct_id && words[d + 2] == member && words[d + 3] == opcodes::DECOR_OFFSET)
                .map(|d| (words[d + 4], words[d + 3]));
            if let Some((value, _)) = decoration {
                offsets.push(value);
            }
        }
        if offsets.len() == 4 {
            layouts.push(offsets);
        }
    }
    assert!(layouts.iter().any(|offsets| offsets == &vec![0, 16, 32, 48]), "mvp std140 layout, got {layouts:?}");
}

#[test]
fn spirv_rejects_unknown_varying_semantic() {
    let src = r#"
struct FSIn  { [[prism::semantic(FOO)]] float2 uv; };
struct FSOut { [[prism::semantic(COLOR0)]] float4 color; };
[[prism::fragment]]
struct FSOut fs_main(struct FSIn i) {
    struct FSOut o;
    o.color = splat4(i.uv.x);
    return o;
}
"#;
    let (_, program) = compile(&format!("{PRISM_PRELUDE}\n{src}"));
    let error = crate::spirv::emit(&program).expect_err("unsupported semantic");
    assert!(error.contains("unsupported varying semantic 'FOO'"), "{error}");
}

const SPIRV_CASES: &[(&str, &str)] = &[
    ("frag", FRAG_SHADER),
    ("vs", VS_SHADER),
    (
        "loop_controls",
        r#"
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
"#,
    ),
    (
        "do_while",
        r#"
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
"#,
    ),
    (
        "early_return",
        r#"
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
"#,
    ),
    (
        "integer_ops",
        r#"
struct FSIn  { [[prism::semantic(TEXCOORD0)]] float2 uv; };
struct FSOut { [[prism::semantic(COLOR0)]] float4 color; };
[[prism::fragment]]
struct FSOut fs_main(struct FSIn i) {
    struct FSOut o;
    int k = (int)(i.uv.x * 4.0f);
    int j = (k & 3) | 1;
    float s = (float)(j ^ 2);
    o.color = splat4(s);
    return o;
}
"#,
    ),
    (
        "unsigned_ops",
        r#"
struct FSIn  { [[prism::semantic(TEXCOORD0)]] float2 uv; };
struct FSOut { [[prism::semantic(COLOR0)]] float4 color; };
[[prism::fragment]]
struct FSOut fs_main(struct FSIn i) {
    struct FSOut o;
    unsigned int a = (unsigned int)(i.uv.x * 40.0f);
    unsigned int b = a / 3u + a % 3u;
    int c = ((int)b << 1) >> 1;
    o.color = splat4((float)c);
    return o;
}
"#,
    ),
    (
        "min_max",
        r#"
struct FSIn  { [[prism::semantic(TEXCOORD0)]] float2 uv; };
struct FSOut { [[prism::semantic(COLOR0)]] float4 color; };
[[prism::fragment]]
struct FSOut fs_main(struct FSIn i) {
    struct FSOut o;
    float2 a = max2(min2(i.uv, splat2(0.75f)), splat2(0.25f));
    o.color = splat4(max(a.y, a.x));
    return o;
}
"#,
    ),
    (
        "switch_chain",
        r#"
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
"#,
    ),
    (
        "nested_loops",
        r#"
struct FSIn  { [[prism::semantic(TEXCOORD0)]] float2 uv; };
struct FSOut { [[prism::semantic(COLOR0)]] float4 color; };
[[prism::fragment]]
struct FSOut fs_main(struct FSIn i) {
    struct FSOut o;
    float k = 0.0f;
    for (int a = 0; a < 4; a = a + 1) {
        for (int b = 0; b < 4; b = b + 1) {
            if (a == b) { k = k + 1.0f; }
        }
    }
    o.color = splat4(k);
    return o;
}
"#,
    ),
    (
        "vertex_sample",
        r#"
struct VSIn  { [[prism::semantic(POSITION)]] float4 pos; [[prism::semantic(TEXCOORD0)]] float2 uv; };
struct VSOut { [[prism::semantic(POSITION)]] float4 pos; [[prism::semantic(TEXCOORD0)]] float2 uv; };
sampler2D heights;
[[prism::vertex]]
struct VSOut vs_main(struct VSIn i) {
    struct VSOut o;
    o.pos = i.pos;
    o.uv = tex2D(heights, i.uv).xy;
    return o;
}
"#,
    ),
    (
        "uniform_swizzle",
        r#"
struct FSIn  { [[prism::semantic(NORMAL)]] float3 normal; };
struct FSOut { [[prism::semantic(COLOR0)]] float4 color; };
float4 light [[prism::uniform]];
[[prism::fragment]]
struct FSOut fs_main(struct FSIn i) {
    struct FSOut o;
    float3 l = light.xyz;
    float ndl = l.x * i.normal.x + l.y * i.normal.y + l.z * i.normal.z;
    o.color = splat4(max(ndl, 0.0f));
    return o;
}
"#,
    ),
    (
        "depth",
        r#"
struct FSIn  { [[prism::semantic(TEXCOORD0)]] float2 uv; };
struct FSOut { [[prism::semantic(DEPTH)]] float depth; [[prism::semantic(COLOR0)]] float4 color; };
[[prism::fragment]]
struct FSOut fs_main(struct FSIn i) {
    struct FSOut o;
    o.depth = i.uv.x;
    o.color = splat4(i.uv.y);
    return o;
}
"#,
    ),
];

#[test]
fn spirv_validates_with_spirv_val_when_available() {
    let directory = std::env::temp_dir().join(format!("glcc-prism-{}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("temp dir");
    for (index, (name, src)) in SPIRV_CASES.iter().enumerate() {
        let (_, program) = compile(&format!("{PRISM_PRELUDE}\n{src}"));
        let bytes = crate::spirv::emit(&program).expect("spirv");
        let path = directory.join(format!("{index}-{name}.spv"));
        std::fs::write(&path, &bytes).expect("write module");
        match std::process::Command::new("spirv-val").args(["--target-env", "vulkan1.0"]).arg(&path).status() {
            Ok(status) if status.success() => {}
            Ok(status) => panic!("spirv-val rejected {name}: {status}"),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                eprintln!("spirv-val not installed; skipping differential validation");
                return;
            }
            Err(error) => panic!("spirv-val: {error}"),
        }
    }
}

/// The committed golden file for a test shader, under
/// `crates/glcc_prism/tests/goldens/`.
fn golden_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/goldens").join(format!("{name}.isa"))
}

fn empty_program() -> Program {
    Program {
        name: "t".into(),
        stage: crate::ir::Stage::Fragment,
        interface: crate::interface::Interface {
            stage: crate::ir::Stage::Fragment,
            entry: "t".into(),
            inputs: vec![],
            outputs: vec![],
            uniforms: vec![],
            samplers: vec![],
        },
        regs: Vec::new(),
        body: Default::default(),
    }
}
