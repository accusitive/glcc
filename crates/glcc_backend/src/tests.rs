//! Registry behavior plus smoke tests for the enabled adapters.

use std::sync::Mutex;

use glcc_mir::{Module, OptLevel};

use crate::{BackendError, EmitOptions, Emitted, MirBackend, Registry, Target};

fn trivial_module() -> Module {
    glcc_mir::parse_module(
        ".func @add sig=(i64, i64) -> i64\n\
         .params %0:i64, %1:i64\n\
         b0:\n\
         \x20 %2:i64 = add %0, %1\n\
         \x20 ret %2\n",
    )
    .expect("trivial module parses")
}

fn elf_object(emitted: &Emitted) -> bool {
    emitted.object.starts_with(b"\x7fELF")
}

#[derive(Debug, PartialEq, Eq)]
struct Record {
    target: Target,
    debug: bool,
    pic: bool,
    opt_level: OptLevel,
    funcs: usize,
}

/// A backend that records every request and returns a fixed object.
struct FakeBackend {
    name: &'static str,
    supported: bool,
    calls: Mutex<Vec<Record>>,
}

impl FakeBackend {
    fn new(name: &'static str, supported: bool) -> Self {
        FakeBackend {
            name,
            supported,
            calls: Mutex::new(Vec::new()),
        }
    }

    /// Registries hold `&'static` backends; tests leak instead of
    /// threading a lifetime through the public API.
    fn leak(self) -> &'static Self {
        Box::leak(Box::new(self))
    }

    fn calls(&self) -> std::sync::MutexGuard<'_, Vec<Record>> {
        self.calls.lock().expect("fake backend lock")
    }
}

impl MirBackend for FakeBackend {
    fn name(&self) -> &'static str {
        self.name
    }

    fn supports(&self, _target: &Target) -> bool {
        self.supported
    }

    fn emit(&self, module: &Module, options: &EmitOptions) -> Result<Emitted, BackendError> {
        self.calls().push(Record {
            target: options.target,
            debug: options.debug,
            pic: options.pic,
            opt_level: options.opt_level,
            funcs: module.funcs.len(),
        });
        Ok(Emitted::new(b"\x7fELF".to_vec(), "fake asm".to_string()))
    }
}

#[test]
fn registry_finds_by_name_and_iterates_in_order() {
    let mut registry = Registry::new();
    assert!(registry.is_empty());
    registry.register(FakeBackend::new("alpha", true).leak());
    registry.register(FakeBackend::new("beta", false).leak());

    assert_eq!(registry.len(), 2);
    assert_eq!(registry.find("alpha").map(MirBackend::name), Some("alpha"));
    assert_eq!(registry.find("beta").map(MirBackend::name), Some("beta"));
    assert!(registry.find("gamma").is_none());
    assert_eq!(registry.iter().map(MirBackend::name).collect::<Vec<_>>(), ["alpha", "beta"]);
}

#[test]
fn default_for_picks_first_supporting_backend() {
    let mut registry = Registry::new();
    registry.register(FakeBackend::new("first", false).leak());
    registry.register(FakeBackend::new("second", true).leak());
    registry.register(FakeBackend::new("third", true).leak());

    assert_eq!(registry.default_for(&Target::X86_64).map(MirBackend::name), Some("second"));
}

#[test]
fn default_for_is_none_without_support() {
    let mut registry = Registry::new();
    registry.register(FakeBackend::new("only", false).leak());
    assert!(registry.default_for(&Target::X86_64).is_none());
}

#[test]
fn takes_asm_prefix_defaults_to_false() {
    assert!(!FakeBackend::new("fake", true).leak().takes_asm_prefix());
}

#[cfg(feature = "native")]
#[test]
fn native_takes_the_asm_prefix() {
    // The native backend assembles file-scope asm in process and
    // merges it into the object, so the driver must hand it over.
    assert!(crate::NativeBackend.takes_asm_prefix());
}

#[cfg(feature = "template")]
#[test]
fn template_does_not_take_the_asm_prefix() {
    assert!(!crate::TemplateBackend.takes_asm_prefix());
}

#[cfg(feature = "cranelift")]
#[test]
fn cranelift_takes_the_asm_prefix() {
    assert!(crate::CraneliftBackend.takes_asm_prefix());
}

#[test]
#[should_panic(expected = "backend 'dup' registered twice")]
fn duplicate_backend_names_panic() {
    let mut registry = Registry::new();
    registry.register(FakeBackend::new("dup", true).leak());
    registry.register(FakeBackend::new("dup", true).leak());
}

#[test]
fn emit_forwards_module_and_options() {
    let backend = FakeBackend::new("fake", true).leak();
    let mut registry = Registry::new();
    registry.register(backend);

    let module = trivial_module();
    let options = EmitOptions {
        debug: true,
        pic: true,
        opt_level: OptLevel::Speed,
        ..EmitOptions::new(Target::X86_64)
    };
    let emitted = registry.find("fake").expect("registered").emit(&module, &options).expect("fake emit");

    assert_eq!(emitted, Emitted::new(b"\x7fELF".to_vec(), "fake asm".to_string()));
    assert_eq!(
        backend.calls().as_slice(),
        [Record {
            target: Target::X86_64,
            debug: true,
            pic: true,
            opt_level: OptLevel::Speed,
            funcs: 1,
        }]
    );
}

#[test]
fn emit_options_default_to_the_host_target() {
    let options = EmitOptions::default();
    assert_eq!(options.target, Target::native());
    assert!(!options.debug);
    assert!(!options.pic);
    assert_eq!(options.opt_level, OptLevel::None);
}

#[test]
fn builtins_expose_enabled_adapters_in_preference_order() {
    let registry = Registry::with_builtins();

    let expected = vec![
        #[cfg(feature = "cranelift")]
        "cranelift",
        #[cfg(feature = "native")]
        "native",
        #[cfg(feature = "wasm")]
        "wasm",
        #[cfg(feature = "template")]
        "template",
    ];

    assert_eq!(registry.iter().map(MirBackend::name).collect::<Vec<_>>(), expected);
    for name in &expected {
        assert!(registry.find(name).is_some(), "{name} should be registered");
    }

    // `default_for` is first-past-the-post: Cranelift wins when built in,
    // otherwise native, and template only when it is the only candidate.
    #[cfg(feature = "cranelift")]
    assert_eq!(registry.default_for(&Target::X86_64).map(MirBackend::name), Some("cranelift"));
    #[cfg(all(feature = "native", not(feature = "cranelift")))]
    assert_eq!(registry.default_for(&Target::X86_64).map(MirBackend::name), Some("native"));
    #[cfg(all(feature = "template", not(any(feature = "native", feature = "cranelift"))))]
    assert_eq!(registry.default_for(&Target::X86_64).map(MirBackend::name), Some("template"));
}

#[cfg(feature = "native")]
mod native_adapter {
    use super::*;
    use crate::NativeBackend;

    fn eh_module() -> Module {
        glcc_mir::parse_module(
            ".extern @__gxx_personality_v0 sig=() -> i32\n\
             .func @eh sig=() -> void personality=@__gxx_personality_v0\n\
             b0:\n\
             \x20 ret\n",
        )
        .expect("EH module parses")
    }

    #[test]
    fn supports_elf_targets_and_windows_x86_64() {
        let backend = NativeBackend;
        assert!(backend.supports(&Target::X86_64));
        assert!(backend.supports(&Target::AARCH64));
        assert!(backend.supports(&Target::PPC64));
        assert!(backend.supports(&Target::PS3));
        assert!(backend.supports(&Target::WINDOWS_X86_64_GNU));
        // Both Win64 toolchain flavors share the codegen; only the C++
        // EH personality differs (see `rejects_msvc_cxx_eh`).
        assert!(backend.supports(&Target::WINDOWS_X86_64));
        assert!(backend.supports(&Target::RISCV64));
    }

    #[test]
    fn emits_coff_object_for_msvc() {
        let emitted = NativeBackend.emit(&trivial_module(), &EmitOptions::new(Target::WINDOWS_X86_64)).expect("native MSVC emit");
        let sections = coff_sections(&emitted);
        assert!(sections.iter().any(|s| s == ".text"), "{sections:?}");
    }

    #[test]
    fn rejects_msvc_cxx_eh() {
        let error = NativeBackend
            .emit(&eh_module(), &EmitOptions::new(Target::WINDOWS_X86_64))
            .expect_err("MSVC C++ EH is unsupported");
        assert!(error.contains("MSVC"), "{error}");
    }

    #[test]
    fn emits_elf_object() {
        let emitted = NativeBackend.emit(&trivial_module(), &EmitOptions::new(Target::X86_64)).expect("native emit");
        assert!(elf_object(&emitted), "expected an ELF image");
        assert!(emitted.asm.is_empty(), "printer output is not assembler text");
    }

    fn coff_sections(emitted: &Emitted) -> Vec<String> {
        use object::{Object, ObjectSection};
        let file = object::File::parse(emitted.object.as_slice()).expect("COFF object parses");
        assert_eq!(file.format(), object::BinaryFormat::Coff);
        file.sections().filter_map(|s| s.name().ok()).map(|n| n.to_string()).collect()
    }

    #[test]
    fn emits_coff_object() {
        let emitted = NativeBackend
            .emit(&trivial_module(), &EmitOptions::new(Target::WINDOWS_X86_64_GNU))
            .expect("native Windows emit");
        let sections = coff_sections(&emitted);
        assert!(sections.iter().any(|s| s == ".text"), "{sections:?}");
        assert!(!sections.iter().any(|s| s == ".eh_frame"), "{sections:?}");
    }

    #[test]
    fn emits_with_debug_requested() {
        let options = EmitOptions {
            debug: true,
            ..EmitOptions::new(Target::X86_64)
        };
        let emitted = NativeBackend.emit(&trivial_module(), &options).expect("native emit with debug");
        assert!(elf_object(&emitted));
    }

    #[test]
    fn emits_elf_object_for_riscv64() {
        let emitted = NativeBackend.emit(&trivial_module(), &EmitOptions::new(Target::RISCV64)).expect("native riscv64 emit");
        assert!(elf_object(&emitted), "expected an ELF image");
        // EF_RISCV_RVC | EF_RISCV_FLOAT_ABI_DOUBLE.
        assert_eq!(u32::from_le_bytes(emitted.object[48..52].try_into().unwrap()) & 0x7, 0x5);
    }

    #[test]
    fn emits_exception_handling_on_x86_64() {
        let emitted = NativeBackend.emit(&eh_module(), &EmitOptions::new(Target::X86_64)).expect("native EH emit");
        assert!(elf_object(&emitted), "expected an ELF image");
    }

    #[test]
    fn emits_seh_unwind_tables_on_windows_x86_64() {
        use object::{Object, ObjectSection};
        let emitted = NativeBackend
            .emit(&eh_module(), &EmitOptions::new(Target::WINDOWS_X86_64_GNU))
            .expect("native Windows EH emit");
        let sections = coff_sections(&emitted);
        assert!(sections.iter().any(|s| s == ".pdata"), "{sections:?}");
        assert!(sections.iter().any(|s| s == ".xdata"), "{sections:?}");
        assert!(!sections.iter().any(|s| s == ".eh_frame"), "{sections:?}");

        let file = object::File::parse(emitted.object.as_slice()).expect("COFF object parses");
        // One RUNTIME_FUNCTION: BeginAddress, EndAddress, UnwindInfoAddress,
        // all image-relative (ADDR32NB), never an absolute ADDR32.
        let pdata = file.section_by_name(".pdata").expect(".pdata");
        assert_eq!(pdata.size(), 12);
        let rva = object::pe::IMAGE_REL_AMD64_ADDR32NB.0;
        let types: Vec<u16> = pdata
            .relocations()
            .map(|(_, r)| match r.flags() {
                object::RelocationFlags::Coff { typ } => typ.0,
                other => panic!("unexpected .pdata relocation flags {other:?}"),
            })
            .collect();
        assert_eq!(types, vec![rva; 3]);

        // UNWIND_INFO starts with version 1 in the low three bits.
        let xdata = file.section_by_name(".xdata").expect(".xdata");
        let info = xdata.data().expect(".xdata data");
        assert_eq!(info[0] & 0x7, 1, "UNWIND_INFO version");
    }

    #[test]
    fn rejects_exception_handling_on_other_arches() {
        let error = NativeBackend
            .emit(&eh_module(), &EmitOptions::new(Target::AARCH64))
            .expect_err("EH is unsupported on aarch64");
        assert!(error.contains("exception handling"), "{error}");
    }
}

#[cfg(feature = "cranelift")]
mod cranelift_adapter {
    use super::*;
    use crate::CraneliftBackend;

    #[test]
    fn supports_every_frontend_target() {
        let backend = CraneliftBackend;
        for target in [Target::X86_64, Target::AARCH64, Target::RISCV64, Target::WINDOWS_X86_64, Target::WINDOWS_X86_64_GNU] {
            assert!(backend.supports(&target), "{target:?} should be supported");
        }
        assert!(!backend.supports(&Target::PPC64));
        assert!(!backend.supports(&Target::PS3));
        // WebAssembly belongs to the `wasm` backend; Cranelift has no
        // lowering for it at all.
        assert!(!backend.supports(&Target::WASM32));
    }

    #[test]
    #[should_panic(expected = "no WebAssembly lowering")]
    fn wasm_target_is_a_hard_panic() {
        let _ = CraneliftBackend.emit(&trivial_module(), &EmitOptions::new(Target::WASM32));
    }

    #[test]
    fn emits_elf_object() {
        let emitted = CraneliftBackend.emit(&trivial_module(), &EmitOptions::new(Target::X86_64)).expect("cranelift emit");
        assert!(elf_object(&emitted), "expected an ELF image");
    }

    #[test]
    fn emits_with_debug_requested() {
        let options = EmitOptions {
            debug: true,
            ..EmitOptions::new(Target::X86_64)
        };
        let emitted = CraneliftBackend.emit(&trivial_module(), &options).expect("cranelift emit with debug");
        assert!(elf_object(&emitted));
    }
}
