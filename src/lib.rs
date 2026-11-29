pub mod driver;
// The Win64 `.pdata`/`.xdata` emitter now lives with the backend that
// produces the unwind records; keep the historical path working.
#[cfg(feature = "cranelift")]
pub use glcc_backend::winunwind;

#[cfg(not(any(feature = "cranelift", feature = "native")))]
compile_error!("glcc needs a code generator: enable the `cranelift` or `native` feature");
