//! Raw FFI to the vendored shokado library, via the C shim in
//! `native/shokado_shim.c`. Everything shokado-shaped (builder
//! frames, slices, named-type operands) stays in C; this module
//! only marshals plain scalars and strings.
//!
//! Opcodes, bind kinds, stages, and scalar kinds are passed by NAME
//! and resolved in the shim, so Rust never hard-codes shokado enum
//! values.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::ptr::NonNull;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Operand {
    pub word: u32,
    pub high: u32,
    pub flags: u32,
}

impl Operand {
    pub const NONE: Operand = Operand { word: 0, high: 0, flags: 0 };
    pub fn value(word: u32) -> Operand {
        Operand { word, high: 0, flags: 0 }
    }
    pub fn literal(word: u32) -> Operand {
        Operand { word, high: 0, flags: 1 }
    }
    pub fn word(self) -> u32 {
        self.word
    }
    pub fn is_none(self) -> bool {
        self.flags & 1 == 0 && self.word == 0
    }
}

/// One binding: either a bind kind + number ("location", 3) or a
/// builtin ("position"). `kind`/`builtin`/`interpolate` are shokado
/// table names.
#[derive(Clone, Debug)]
pub struct Binding {
    pub kind: Option<&'static str>,
    pub builtin: Option<&'static str>,
    pub interpolate: Option<&'static str>,
    pub number: u32,
}

impl Binding {
    pub fn kind(kind: &'static str, number: u32) -> Binding {
        Binding { kind: Some(kind), builtin: None, interpolate: None, number }
    }
    pub fn builtin(name: &'static str) -> Binding {
        Binding { kind: None, builtin: Some(name), interpolate: None, number: 0 }
    }
    pub fn flat(mut self) -> Binding {
        self.interpolate = Some("flat");
        self
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CBinding {
    kind: *const c_char,
    builtin: *const c_char,
    interpolate: *const c_char,
    number: u32,
}

fn cstr(s: &str) -> CString {
    CString::new(s).expect("shokado name contains NUL")
}

/// An opaque shokado type handle.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Type(pub *const c_void);

unsafe impl Send for Type {}

pub struct Skd {
    ptr: NonNull<c_void>,
    error_hint: String,
}

impl Skd {
    pub fn new() -> Result<Skd, String> {
        let ptr = unsafe { glcc_skd_new() };
        let ptr = NonNull::new(ptr).ok_or("shokado: context init failed")?;
        Ok(Skd { ptr: ptr.cast(), error_hint: String::new() })
    }

    fn error(&self) -> String {
        let c = unsafe { glcc_skd_error(self.ptr.as_ptr()) };
        if c.is_null() {
            return "shokado error".to_string();
        }
        let msg = unsafe { CStr::from_ptr(c) }.to_string_lossy().into_owned();
        if msg.is_empty() {
            if self.error_hint.is_empty() {
                "shokado: operation failed".to_string()
            } else {
                self.error_hint.clone()
            }
        } else {
            msg
        }
    }

    fn check(&mut self, ok: bool, hint: &str) -> Result<(), String> {
        if ok && unsafe { glcc_skd_ok(self.ptr.as_ptr()) } {
            self.error_hint.clear();
            Ok(())
        } else {
            self.error_hint = hint.to_string();
            Err(self.error())
        }
    }

    fn type_of(&mut self, ptr: *const c_void, hint: &str) -> Result<Type, String> {
        if ptr.is_null() {
            self.error_hint = hint.to_string();
            return Err(self.error());
        }
        Ok(Type(ptr))
    }

    pub fn scalar(&mut self, kind: &str, bits: u32) -> Result<Type, String> {
        let ptr = unsafe { glcc_skd_type_scalar(self.ptr.as_ptr(), cstr(kind).as_ptr(), bits) };
        self.type_of(ptr, "scalar type")
    }

    pub fn vector(&mut self, elem: Type, lanes: u32) -> Result<Type, String> {
        let ptr = unsafe { glcc_skd_type_vector(self.ptr.as_ptr(), elem.0, lanes) };
        self.type_of(ptr, "vector type")
    }

    pub fn array(&mut self, elem: Type, count: u64) -> Result<Type, String> {
        let ptr = unsafe { glcc_skd_type_array(self.ptr.as_ptr(), elem.0, count) };
        self.type_of(ptr, "array type")
    }

    pub fn struct_ty(
        &mut self,
        name: &str,
        fields: &[Type],
        field_names: &[&str],
        layout: &str,
        bound: bool,
    ) -> Result<Type, String> {
        assert_eq!(fields.len(), field_names.len());
        let mut field_ptrs: Vec<*const c_void> = fields.iter().map(|t| t.0).collect();
        let name_c = cstr(name);
        let names: Vec<CString> = field_names.iter().map(|n| cstr(n)).collect();
        let name_ptrs: Vec<*const c_char> = names.iter().map(|n| n.as_ptr()).collect();
        let ptr = unsafe {
            glcc_skd_type_struct(
                self.ptr.as_ptr(),
                name_c.as_ptr(),
                field_ptrs.as_mut_ptr(),
                name_ptrs.as_ptr(),
                fields.len() as u32,
                cstr(layout).as_ptr(),
                bound,
            )
        };
        self.type_of(ptr, "struct type")
    }

    pub fn sig(&mut self, result: Type, params: &[Type], contexts: u32) -> Result<Type, String> {
        let mut ptrs: Vec<*const c_void> = params.iter().map(|t| t.0).collect();
        let ptr = unsafe {
            glcc_skd_type_sig(self.ptr.as_ptr(), result.0, ptrs.as_mut_ptr(), params.len() as u32, contexts)
        };
        self.type_of(ptr, "signature type")
    }

    pub fn image(&mut self, texel: Type, dims: u32, kind: &str) -> Result<Type, String> {
        let ptr = unsafe { glcc_skd_type_image(self.ptr.as_ptr(), texel.0, dims, cstr(kind).as_ptr(), false) };
        self.type_of(ptr, "image type")
    }

    pub fn sampler(&mut self) -> Type {
        Type(unsafe { glcc_skd_type_sampler(self.ptr.as_ptr()) })
    }

    pub fn void(&mut self) -> Type {
        Type(unsafe { glcc_skd_type_void(self.ptr.as_ptr()) })
    }

    pub fn ref_ty(&mut self, target: Type, space: &str) -> Result<Type, String> {
        let ptr = unsafe { glcc_skd_type_ref(self.ptr.as_ptr(), target.0, cstr(space).as_ptr()) };
        self.type_of(ptr, "ref type")
    }

    /// Bindings plus the owning CStrings behind their pointers; the
    /// strings must outlive the shim call.
    fn c_bindings(bindings: &[Binding]) -> (Vec<CBinding>, Vec<CString>) {
        let owned = |s: Option<&str>| s.map(cstr);
        let mut strings: Vec<CString> = Vec::new();
        let mut out = Vec::new();
        for b in bindings {
            let kind = owned(b.kind);
            let builtin = owned(b.builtin);
            let interpolate = owned(b.interpolate);
            let ptr = |s: &Option<CString>| {
                s.as_ref().map(|s| s.as_ptr()).unwrap_or(std::ptr::null())
            };
            out.push(CBinding {
                kind: ptr(&kind),
                builtin: ptr(&builtin),
                interpolate: ptr(&interpolate),
                number: b.number,
            });
            strings.extend([kind, builtin, interpolate].into_iter().flatten());
        }
        (out, strings)
    }

    pub fn global_bind(&mut self, name: &str, ty: Type, binding: &Binding) -> Result<u32, String> {
        let (mut cs, _owned) = Self::c_bindings(std::slice::from_ref(binding));
        let id = unsafe {
            glcc_skd_global_bind(self.ptr.as_ptr(), cstr(name).as_ptr(), ty.0, cs[0])
        };
        if id == u32::MAX {
            self.error_hint = format!("global '{name}'");
            Err(self.error())
        } else {
            Ok(id)
        }
    }

    pub fn function_begin(
        &mut self,
        name: &str,
        sig: Type,
        stage: &str,
        inputs: &[Binding],
        outputs: &[Binding],
    ) -> Result<(), String> {
        let (mut ins, _owned_ins) = Self::c_bindings(inputs);
        let (mut outs, _owned_outs) = Self::c_bindings(outputs);
        let ok = unsafe {
            glcc_skd_function_begin(
                self.ptr.as_ptr(),
                cstr(name).as_ptr(),
                sig.0,
                cstr(stage).as_ptr(),
                ins.as_mut_ptr(),
                inputs.len() as u32,
                outs.as_mut_ptr(),
                outputs.len() as u32,
            )
        };
        self.check(ok, "function begin")
    }

    pub fn function_end(&mut self) -> Result<(), String> {
        let ok = unsafe { glcc_skd_function_end(self.ptr.as_ptr()) };
        self.check(ok, "function end")
    }

    pub fn finish(&mut self) -> Result<(), String> {
        let ok = unsafe { glcc_skd_finish(self.ptr.as_ptr()) };
        self.check(ok, "builder finish")
    }

    pub fn build_if(&mut self, cond: Operand) -> Result<u32, String> {
        let block = unsafe { glcc_skd_build_if(self.ptr.as_ptr(), cond) };
        if block == 0 {
            self.error_hint = "build if".to_string();
            Err(self.error())
        } else {
            Ok(block)
        }
    }

    pub fn build_loop(&mut self) -> Result<u32, String> {
        let block = unsafe { glcc_skd_build_loop(self.ptr.as_ptr()) };
        if block == 0 {
            self.error_hint = "build loop".to_string();
            Err(self.error())
        } else {
            Ok(block)
        }
    }

    pub fn block_begin(&mut self, block: u32) -> Result<(), String> {
        let ok = unsafe { glcc_skd_block_begin(self.ptr.as_ptr(), block) };
        self.check(ok, "block begin")
    }

    pub fn block_end(&mut self) -> Result<(), String> {
        let ok = unsafe { glcc_skd_block_end(self.ptr.as_ptr()) };
        self.check(ok, "block end")
    }

    pub fn terminator(&mut self, op: &str, ops: &[Operand]) -> Result<(), String> {
        let mut ops = ops.to_vec();
        let ok = unsafe {
            glcc_skd_terminator(self.ptr.as_ptr(), cstr(op).as_ptr(), ops.as_mut_ptr(), ops.len() as u32)
        };
        self.check(ok, &format!("terminator {op}"))
    }

    pub fn build(&mut self, op: &str, result_ty: Type, ops: &[Operand]) -> Result<Operand, String> {
        let mut ops = ops.to_vec();
        let result = unsafe {
            glcc_skd_build(self.ptr.as_ptr(), cstr(op).as_ptr(), result_ty.0, ops.as_mut_ptr(), ops.len() as u32)
        };
        if result.is_none() {
            self.error_hint = format!("build {op}");
            Err(self.error())
        } else {
            Ok(result)
        }
    }

    /// Build with no result (side-effect-only instructions).
    pub fn build_void(&mut self, op: &str, ops: &[Operand]) -> Result<(), String> {
        let mut ops = ops.to_vec();
        let result = unsafe {
            glcc_skd_build(self.ptr.as_ptr(), cstr(op).as_ptr(), std::ptr::null(), ops.as_mut_ptr(), ops.len() as u32)
        };
        let _ = result;
        self.check(unsafe { glcc_skd_ok(self.ptr.as_ptr()) }, &format!("build {op}"))
    }

    pub fn named_type(&mut self, ty: Type) -> Result<Operand, String> {
        let op = unsafe { glcc_skd_named_type(self.ptr.as_ptr(), ty.0) };
        if op.is_none() {
            self.error_hint = "named type".to_string();
            Err(self.error())
        } else {
            Ok(op)
        }
    }

    pub fn literal(&mut self, ty: Type, imm: u64) -> Operand {
        unsafe { glcc_skd_literal(self.ptr.as_ptr(), ty.0, imm) }
    }

    pub fn number(&mut self, ty: Type, n: i64) -> Result<Operand, String> {
        let op = unsafe { glcc_skd_number(self.ptr.as_ptr(), ty.0, n) };
        if op.is_none() {
            self.error_hint = "number".to_string();
            Err(self.error())
        } else {
            Ok(op)
        }
    }

    pub fn convert(&mut self, value: Operand, from: Type, to: Type) -> Result<Operand, String> {
        let op = unsafe { glcc_skd_convert(self.ptr.as_ptr(), value, from.0, to.0) };
        if op.is_none() {
            self.error_hint = "convert".to_string();
            Err(self.error())
        } else {
            Ok(op)
        }
    }

    pub fn phi_patch(&mut self, phi: u32, index: u32, op: Operand) -> Result<(), String> {
        let ok = unsafe { glcc_skd_phi_patch(self.ptr.as_ptr(), phi, index, op) };
        self.check(ok, "phi patch")
    }

    pub fn verify(&mut self) -> Result<(), String> {
        let ok = unsafe { glcc_skd_verify(self.ptr.as_ptr()) };
        if ok {
            self.error_hint.clear();
            Ok(())
        } else {
            self.error_hint = "shokado verification failed".to_string();
            Err(self.error())
        }
    }

    pub fn print(&mut self) -> Result<String, String> {
        let mut out: *mut c_char = std::ptr::null_mut();
        let ok = unsafe { glcc_skd_print(self.ptr.as_ptr(), &mut out) };
        if !ok || out.is_null() {
            self.error_hint = "print".to_string();
            return Err(self.error());
        }
        let text = unsafe { CStr::from_ptr(out) }.to_string_lossy().into_owned();
        unsafe { glcc_skd_free_bytes(out.cast()) };
        Ok(text)
    }

    pub fn write_image(&mut self) -> Result<Vec<u8>, String> {
        let mut out: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let ok = unsafe { glcc_skd_write_image(self.ptr.as_ptr(), &mut out, &mut len) };
        if !ok || out.is_null() {
            self.error_hint = "write image".to_string();
            return Err(self.error());
        }
        let bytes = unsafe { std::slice::from_raw_parts(out, len as usize) }.to_vec();
        unsafe { glcc_skd_free_bytes(out.cast()) };
        Ok(bytes)
    }

    pub fn gen_spirv(&mut self, entry: &str) -> Result<Vec<u8>, String> {
        let mut out: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let ok = unsafe { glcc_skd_gen_spirv(self.ptr.as_ptr(), cstr(entry).as_ptr(), &mut out, &mut len) };
        if !ok || out.is_null() {
            self.error_hint = "SPIR-V generation".to_string();
            return Err(self.error());
        }
        let bytes = unsafe { std::slice::from_raw_parts(out, len as usize) }.to_vec();
        unsafe { glcc_skd_free_bytes(out.cast()) };
        Ok(bytes)
    }
}

impl Drop for Skd {
    fn drop(&mut self) {
        unsafe { glcc_skd_free(self.ptr.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_module() {
        let mut skd = Skd::new().unwrap();
        let f32_ty = skd.scalar("float", 32).unwrap();
        let f32x2 = skd.vector(f32_ty, 2).unwrap();
        let f32x4 = skd.vector(f32_ty, 4).unwrap();
        let out_struct = skd
            .struct_ty("Color", &[f32x4], &["rgba"], "none", false)
            .unwrap();
        let sig = skd.sig(out_struct, &[f32x2], 0).unwrap();
        skd.function_begin(
            "main",
            sig,
            "Fragment",
            &[Binding::kind("location", 0)],
            &[Binding::kind("color", 0)],
        )
        .unwrap();
        skd.block_begin(0).unwrap();
        let x = skd
            .build("extract", f32_ty, &[Operand::value(1), Operand::literal(0)])
            .unwrap();
        let y = skd
            .build("extract", f32_ty, &[Operand::value(1), Operand::literal(1)])
            .unwrap();
        let one = skd.literal(f32_ty, f32::to_bits(1.0) as u64);
        let color = skd.build("construct", f32x4, &[x, y, x, one]).unwrap();
        let ret = skd.build("construct", out_struct, &[color]).unwrap();
        skd.terminator("return", &[ret]).unwrap();
        skd.block_end().unwrap();
        skd.function_end().unwrap();
        skd.finish().unwrap();
        skd.verify().unwrap();
        let text = skd.print().unwrap();
        assert!(text.contains("fn @main"), "{text}");
        assert!(text.contains("extract"), "{text}");
        let image = skd.write_image().unwrap();
        assert!(!image.is_empty());
        let spirv = skd.gen_spirv("main").unwrap();
        assert_eq!(&spirv[..4], b"\x03\x02\x23\x07", "{spirv:02x?}");
    }

    #[test]
    fn smoke_image_global() {
        let mut skd = Skd::new().unwrap();
        let texel = skd.scalar("float", 32).unwrap();
        let img = skd.image(texel, 2, "texture").unwrap();
        let id = skd.global_bind("tex", img, &Binding::kind("texture", 0)).unwrap();
        assert_eq!(id, 0);
        skd.finish().unwrap();
        skd.verify().unwrap();
    }
}

unsafe extern "C" {
    fn glcc_skd_new() -> *mut c_void;
    fn glcc_skd_free(skd: *mut c_void);
    fn glcc_skd_error(skd: *mut c_void) -> *const c_char;
    fn glcc_skd_ok(skd: *mut c_void) -> bool;
    fn glcc_skd_type_scalar(skd: *mut c_void, kind: *const c_char, bits: u32) -> *const c_void;
    fn glcc_skd_type_vector(skd: *mut c_void, elem: *const c_void, lanes: u32) -> *const c_void;
    fn glcc_skd_type_array(skd: *mut c_void, elem: *const c_void, count: u64) -> *const c_void;
    fn glcc_skd_type_struct(
        skd: *mut c_void,
        name: *const c_char,
        fields: *mut *const c_void,
        names: *const *const c_char,
        n: u32,
        layout: *const c_char,
        bound: bool,
    ) -> *const c_void;
    fn glcc_skd_type_sig(
        skd: *mut c_void,
        result: *const c_void,
        params: *mut *const c_void,
        n_params: u32,
        n_contexts: u32,
    ) -> *const c_void;
    fn glcc_skd_type_image(skd: *mut c_void, texel: *const c_void, dims: u32, kind: *const c_char, layered: bool) -> *const c_void;
    fn glcc_skd_type_sampler(skd: *mut c_void) -> *const c_void;
    fn glcc_skd_type_void(skd: *mut c_void) -> *const c_void;
    fn glcc_skd_type_ref(skd: *mut c_void, target: *const c_void, space: *const c_char) -> *const c_void;
    fn glcc_skd_global_bind(skd: *mut c_void, name: *const c_char, ty: *const c_void, binding: CBinding) -> u32;
    fn glcc_skd_function_begin(
        skd: *mut c_void,
        name: *const c_char,
        sig: *const c_void,
        stage: *const c_char,
        inputs: *mut CBinding,
        n_inputs: u32,
        outputs: *mut CBinding,
        n_outputs: u32,
    ) -> bool;
    fn glcc_skd_function_end(skd: *mut c_void) -> bool;
    fn glcc_skd_finish(skd: *mut c_void) -> bool;
    fn glcc_skd_build_if(skd: *mut c_void, cond: Operand) -> u32;
    fn glcc_skd_build_loop(skd: *mut c_void) -> u32;
    fn glcc_skd_block_begin(skd: *mut c_void, block: u32) -> bool;
    fn glcc_skd_block_end(skd: *mut c_void) -> bool;
    fn glcc_skd_terminator(skd: *mut c_void, op: *const c_char, ops: *mut Operand, n_ops: u32) -> bool;
    fn glcc_skd_build(skd: *mut c_void, op: *const c_char, result_ty: *const c_void, ops: *mut Operand, n_ops: u32) -> Operand;
    fn glcc_skd_named_type(skd: *mut c_void, ty: *const c_void) -> Operand;
    fn glcc_skd_literal(skd: *mut c_void, ty: *const c_void, imm: u64) -> Operand;
    fn glcc_skd_number(skd: *mut c_void, ty: *const c_void, number: i64) -> Operand;
    fn glcc_skd_convert(skd: *mut c_void, value: Operand, from: *const c_void, to: *const c_void) -> Operand;
    fn glcc_skd_phi_patch(skd: *mut c_void, phi: u32, index: u32, op: Operand) -> bool;
    fn glcc_skd_verify(skd: *mut c_void) -> bool;
    fn glcc_skd_print(skd: *mut c_void, out_text: *mut *mut c_char) -> bool;
    fn glcc_skd_write_image(skd: *mut c_void, out: *mut *mut u8, out_len: *mut u64) -> bool;
    fn glcc_skd_gen_spirv(skd: *mut c_void, entry: *const c_char, out: *mut *mut u8, out_len: *mut u64) -> bool;
    fn glcc_skd_free_bytes(bytes: *mut c_void);
}
