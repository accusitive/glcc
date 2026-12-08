//! Native x86-64 SIMD: the 128-bit shapes the MIR vectorizers produce
//! (integer add/sub/mul/shift, float add/sub/mul) select SSE2 and
//! execute correctly.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

const MIR: &str = r#"
.func @vadd sig=(ptr(i32), ptr(i32), ptr(i32)) -> void
.params %0:ptr(i32), %1:ptr(i32), %2:ptr(i32)
b0:
  %3:v4xi32 = load %0
  %4:v4xi32 = load %1
  %5:v4xi32 = add %3, %4
  store %2, %5
  ret

.func @vsub sig=(ptr(i32), ptr(i32), ptr(i32)) -> void
.params %0:ptr(i32), %1:ptr(i32), %2:ptr(i32)
b0:
  %3:v4xi32 = load %0
  %4:v4xi32 = load %1
  %5:v4xi32 = sub %3, %4
  store %2, %5
  ret

.func @vmul sig=(ptr(i32), ptr(i32), ptr(i32)) -> void
.params %0:ptr(i32), %1:ptr(i32), %2:ptr(i32)
b0:
  %3:v4xi32 = load %0
  %4:v4xi32 = load %1
  %5:v4xi32 = mul %3, %4
  store %2, %5
  ret

.func @vshl sig=(ptr(i32), ptr(i32)) -> void
.params %0:ptr(i32), %1:ptr(i32)
b0:
  %2:v4xi32 = load %0
  %3:v4xi32 = splat 3
  %4:v4xi32 = shl %2, %3
  store %1, %4
  ret

.func @vsplat sig=(ptr(i32), i32) -> void
.params %0:ptr(i32), %1:i32
b0:
  %2:v4xi32 = splat %1
  store %0, %2
  ret

.func @vextract sig=(ptr(i32)) -> i32
.params %0:ptr(i32)
b0:
  %1:v4xi32 = load %0
  %2:i32 = extractlane %1, 2
  ret %2

.func @vmul8 sig=(ptr(i8), ptr(i8), ptr(i8)) -> void
.params %0:ptr(i8), %1:ptr(i8), %2:ptr(i8)
b0:
  %3:v16xi8 = load %0
  %4:v16xi8 = load %1
  %5:v16xi8 = mul %3, %4
  store %2, %5
  ret

.func @vfadd sig=(ptr(f32), ptr(f32), ptr(f32)) -> void
.params %0:ptr(f32), %1:ptr(f32), %2:ptr(f32)
b0:
  %3:v4xf32 = load %0
  %4:v4xf32 = load %1
  %5:v4xf32 = fadd %3, %4
  store %2, %5
  ret

.func @vfmul sig=(ptr(f64), ptr(f64), ptr(f64)) -> void
.params %0:ptr(f64), %1:ptr(f64), %2:ptr(f64)
b0:
  %3:v2xf64 = load %0
  %4:v2xf64 = load %1
  %5:v2xf64 = fmul %3, %4
  store %2, %5
  ret

.func @vcmp sig=(ptr(i32), ptr(i32), ptr(i32)) -> void
.params %0:ptr(i32), %1:ptr(i32), %2:ptr(i32)
b0:
  %3:v4xi32 = load %0
  %4:v4xi32 = load %1
  %5:v4xi32 = icmp.slt %3, %4
  store %2, %5
  ret

.func @vfneg sig=(ptr(f32), ptr(f32)) -> void
.params %0:ptr(f32), %1:ptr(f32)
b0:
  %2:v4xf32 = load %0
  %3:v4xf32 = fneg %2
  store %1, %3
  ret

.func @vfcmp sig=(ptr(f32), ptr(f32), ptr(i32)) -> void
.params %0:ptr(f32), %1:ptr(f32), %2:ptr(i32)
b0:
  %3:v4xf32 = load %0
  %4:v4xf32 = load %1
  %5:v4xi32 = fcmp.le %3, %4
  store %2, %5
  ret

.func @vargret sig=(v4xf32, v4xf32) -> v4xf32
.params %0:v4xf32, %1:v4xf32
b0:
  %2:v4xf32 = fmul %0, %1
  %3:v4xf32 = fadd %2, %0
  %4:v4xf32 = fadd %3, %1
  ret %4

.func @vwrap sig=(struct<16>{0:v4xf32}) -> struct<16>{0:v4xf32}
.params %0:struct<16>{0:v4xf32}
b0:
  %2:ptr(struct<16>{0:v4xf32}) = alloca struct<16>{0:v4xf32}
  %3:ptr(v4xf32) = gep %2, field 0
  store %2, %0
  %4:v4xf32 = load %3
  %5:v4xf32 = splat f32:0x40400000
  %6:v4xf32 = fmul %4, %5
  store %3, %6
  %7:struct<16>{0:v4xf32} = load %2
  ret %7
"#;

const MAIN_C: &str = r#"
#include <stdio.h>

void vadd(int *a, int *b, int *o);
void vsub(int *a, int *b, int *o);
void vmul(int *a, int *b, int *o);
void vshl(int *a, int *o);
void vsplat(int *o, int v);
int vextract(int *a);
void vmul8(signed char *a, signed char *b, signed char *o);
void vfadd(float *a, float *b, float *o);
void vfmul(double *a, double *b, double *o);
void vcmp(int *a, int *b, int *o);
void vfneg(float *a, float *o);
void vfcmp(float *a, float *b, int *o);

typedef float v4sf __attribute__((vector_size(16)));
v4sf vargret(v4sf, v4sf);

struct S { v4sf v; };
struct S vwrap(struct S);

int main(void) {
    int a[4] = {1, 2, 3, 4};
    int b[4] = {10, 20, 30, 40};
    int o[4] = {0};

    vadd(a, b, o);
    printf("add %d %d %d %d\n", o[0], o[1], o[2], o[3]);
    vsub(a, b, o);
    printf("sub %d %d %d %d\n", o[0], o[1], o[2], o[3]);
    vmul(a, b, o);
    printf("mul %d %d %d %d\n", o[0], o[1], o[2], o[3]);
    vshl(a, o);
    printf("shl %d %d %d %d\n", o[0], o[1], o[2], o[3]);
    vsplat(o, 7);
    printf("splat %d %d %d %d\n", o[0], o[1], o[2], o[3]);
    printf("extract %d\n", vextract(a));

    signed char x[16], y[16], z[16];
    for (int i = 0; i < 16; i++) { x[i] = i; y[i] = 3; }
    vmul8(x, y, z);
    printf("mul8");
    for (int i = 0; i < 16; i++) printf(" %d", z[i]);
    printf("\n");

    float fa[4] = {1.5f, 2.5f, 3.5f, 4.5f};
    float fb[4] = {1.0f, 2.0f, 4.0f, 8.0f};
    float fo[4];
    vfadd(fa, fb, fo);
    printf("fadd %.1f %.1f %.1f %.1f\n", fo[0], fo[1], fo[2], fo[3]);

    double da[2] = {1.5, 2.5};
    double db[2] = {3.0, 4.0};
    double dov[2];
    vfmul(da, db, dov);
    printf("fmul %.1f %.1f\n", dov[0], dov[1]);

    int ca[4] = {1, -2, 3, 4}, cb[4] = {5, 1, 7, -4}, co[4];
    vcmp(ca, cb, co);
    printf("cmp %d %d %d %d\n", co[0], co[1], co[2], co[3]);

    float na[4] = {1.5f, -2.5f, 0.0f, -0.0f};
    vfneg(na, fo);
    printf("fneg %.1f %.1f %.1f %.1f\n", fo[0], fo[1], fo[2], fo[3]);

    float fa2[4] = {1.5f, -2.5f, 0.0f, -0.0f};
    float fb2[4] = {2.0f, 2.0f, 0.0f, -0.0f};
    vfcmp(fa2, fb2, co);
    printf("fcmp %d %d %d %d\n", co[0], co[1], co[2], co[3]);

    v4sf va = {1.0f, 2.0f, 3.0f, 4.0f};
    v4sf vb = {10.0f, 20.0f, 30.0f, 40.0f};
    v4sf vr = vargret(va, vb);
    printf("argret %.1f %.1f %.1f %.1f\n", vr[0], vr[1], vr[2], vr[3]);

    struct S s;
    s.v = (v4sf){1.0f, 2.0f, 3.0f, 4.0f};
    s = vwrap(s);
    printf("wrap %.1f %.1f %.1f %.1f\n", s.v[0], s.v[1], s.v[2], s.v[3]);
    return 0;
}
"#;

#[test]
fn vector_ops_execute() {
    let mut module = glcc_mir::parse_module(MIR).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native_with_vectors());

    let out = glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64).expect("native object");
    let dir = std::env::temp_dir().join("glcc-native-vector");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("vec.o"), &out.object).unwrap();
    std::fs::write(dir.join("main.c"), MAIN_C).unwrap();

    let run = |cmd: &mut std::process::Command| {
        let out = cmd.output().expect("spawn");
        assert!(out.status.success(), "{cmd:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        out
    };
    run(std::process::Command::new("cc").arg("main.c").arg("vec.o").arg("-o").arg("vec").current_dir(&dir));
    let out = run(std::process::Command::new("./vec").current_dir(&dir));
    let text = String::from_utf8_lossy(&out.stdout);
    let expected = "\
add 11 22 33 44
sub -9 -18 -27 -36
mul 10 40 90 160
shl 8 16 24 32
splat 7 7 7 7
extract 3
mul8 0 3 6 9 12 15 18 21 24 27 30 33 36 39 42 45
fadd 2.5 4.5 7.5 12.5
fmul 4.5 10.0
cmp -1 -1 -1 0
fneg -1.5 2.5 -0.0 0.0
fcmp -1 -1 -1 -1
argret 21.0 62.0 123.0 204.0
wrap 3.0 6.0 9.0 12.0
";
    assert_eq!(text, expected);
}
