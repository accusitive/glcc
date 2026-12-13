//! Shared translation context: the glcc module under construction
//! plus the rustc->glcc symbol/type caches.

use std::cell::RefCell;

use rustc_data_structures::fx::FxHashMap;
use rustc_middle::mir::interpret::AllocId;
use rustc_middle::ty::layout::{
    FnAbiError, FnAbiOfHelpers, FnAbiRequest, HasTyCtxt, LayoutError, LayoutOfHelpers, TyAndLayout,
};
use rustc_middle::ty::{self, Ty, TyCtxt};
use rustc_span::def_id::DefId;

use glcc_mir::{Extern, Func, Global, Module, Signature};

/// Layout/FnAbi query context carrying the typing env of the
/// function currently being translated (associated-type
/// projections only normalize under it).
pub struct LayoutCx<'tcx> {
    pub tcx: TyCtxt<'tcx>,
    pub env: ty::TypingEnv<'tcx>,
}

impl<'tcx> LayoutCx<'tcx> {
    pub fn new(tcx: TyCtxt<'tcx>) -> Self {
        LayoutCx { tcx, env: ty::TypingEnv::fully_monomorphized() }
    }

    pub fn for_def(tcx: TyCtxt<'tcx>, def_id: rustc_span::def_id::DefId) -> Self {
        LayoutCx { tcx, env: ty::TypingEnv::post_analysis(tcx, def_id) }
    }
}

impl<'tcx> HasTyCtxt<'tcx> for LayoutCx<'tcx> {
    fn tcx<'b>(&'b self) -> TyCtxt<'tcx> {
        self.tcx
    }
}

impl<'tcx> rustc_middle::ty::layout::HasTypingEnv<'tcx> for LayoutCx<'tcx> {
    fn typing_env(&self) -> ty::TypingEnv<'tcx> {
        self.env
    }
}

impl<'tcx> rustc_abi::HasDataLayout for LayoutCx<'tcx> {
    fn data_layout(&self) -> &rustc_abi::TargetDataLayout {
        self.tcx.data_layout()
    }
}

impl<'tcx> LayoutOfHelpers<'tcx> for LayoutCx<'tcx> {
    type LayoutOfResult = Result<TyAndLayout<'tcx>, LayoutError<'tcx>>;

    fn handle_layout_err(
        &self,
        err: LayoutError<'tcx>,
        _span: rustc_span::Span,
        _ty: Ty<'tcx>,
    ) -> LayoutError<'tcx> {
        err
    }
}

impl<'tcx> FnAbiOfHelpers<'tcx> for LayoutCx<'tcx> {
    type FnAbiOfResult = &'tcx rustc_target::callconv::FnAbi<'tcx, Ty<'tcx>>;

    fn handle_fn_abi_err(
        &self,
        err: FnAbiError<'tcx>,
        _span: rustc_span::Span,
        request: FnAbiRequest<'tcx>,
    ) -> ! {
        let what = match request {
            FnAbiRequest::OfInstance { instance, .. } => {
                self.tcx.symbol_name(instance).name.to_string()
            }
            FnAbiRequest::OfFnPtr { sig, .. } => format!("fn ptr {sig}"),
        };
        self.tcx
            .dcx()
            .fatal(format!("rustc_codegen_glcc: fn abi for {what} failed: {err:?}"))
    }
}

/// `tcx.layout_of` equivalent under `LayoutCx`.
pub fn layout_of_ty<'tcx>(
    cx: &LayoutCx<'tcx>,
    ty: Ty<'tcx>,
) -> Result<TyAndLayout<'tcx>, String> {
    use rustc_middle::ty::layout::LayoutOf;
    cx.layout_of(ty)
        .map_err(|e| format!("layout of `{ty}` failed: {e}"))
}

/// Whole-crate translation state.
pub struct Ctx<'tcx> {
    pub tcx: TyCtxt<'tcx>,
    pub module: Module,
    /// rustc Ty -> glcc Ty (see ty.rs; cycles only close through
    /// pointers, which map to `ptr(Void)`, so caching after the fact
    /// is safe).
    pub ty_cache: RefCell<FxHashMap<Ty<'tcx>, glcc_mir::Ty>>,
    pub ty_depth: RefCell<usize>,
    pub ty_stack: RefCell<Vec<String>>,
    pub layout_cache: RefCell<FxHashMap<Ty<'tcx>, TyAndLayout<'tcx>>>,
    /// Defined functions, by monomorphized instance.
    pub funcs: FxHashMap<ty::Instance<'tcx>, Func>,
    /// Their glcc signatures (defined or imported), by instance.
    pub sigs: FxHashMap<ty::Instance<'tcx>, Signature>,
    /// Imported functions (upstream / foreign), by instance.
    pub externs: FxHashMap<ty::Instance<'tcx>, Extern>,
    /// Extern helpers referenced by name (intrinsic fallbacks).
    pub externs_by_name: FxHashMap<String, Extern>,
    /// Statics defined in this crate, by DefId.
    pub globals: FxHashMap<DefId, Global>,
    /// Anonymous data (constant allocations), by AllocId.
    pub alloc_globals: FxHashMap<AllocId, Global>,
    /// Every glcc global by name, for anonymous-data dedup.
    pub global_names: FxHashMap<String, Global>,
    /// DefId of the function currently being translated (for
    /// typing-env-sensitive layout/normalization queries).
    pub cur_def: std::cell::Cell<Option<DefId>>,
}

impl<'tcx> Ctx<'tcx> {
    pub fn new(tcx: TyCtxt<'tcx>) -> Self {
        Ctx {
            tcx,
            module: Module::new(),
            ty_cache: RefCell::new(FxHashMap::default()),
            ty_depth: RefCell::new(0),
            ty_stack: RefCell::new(Vec::new()),
            layout_cache: RefCell::new(FxHashMap::default()),
            funcs: FxHashMap::default(),
            sigs: FxHashMap::default(),
            externs: FxHashMap::default(),
            externs_by_name: FxHashMap::default(),
            globals: FxHashMap::default(),
            alloc_globals: FxHashMap::default(),
            global_names: FxHashMap::default(),
            cur_def: std::cell::Cell::new(None),
        }
    }

    pub fn typing_env(&self) -> ty::TypingEnv<'tcx> {
        match self.cur_def.get() {
            Some(def) => ty::TypingEnv::post_analysis(self.tcx, def),
            None => {
                ty::TypingEnv::new(ty::ParamEnv::empty(), ty::TypingMode::PostAnalysis)
            }
        }
    }

    pub fn layout_cx(&self) -> LayoutCx<'tcx> {
        LayoutCx::new(self.tcx)
    }

    /// Layout of a type under reveal-all (cached). Associated-type
    /// projections reaching here via ADT fields are normalized
    /// first (e.g. `<S as BuildHasher>::Hasher`).
    pub fn layout_of(&self, ty: Ty<'tcx>) -> Result<TyAndLayout<'tcx>, String> {
        // Associated-type projections (e.g. `<S as BuildHasher>::Hasher`,
        // `SliceIndex::Output`) only get layouts after normalization;
        // try the current function's env first, then the
        // fully-monomorphized codegen env. Layout queries can also
        // panic internally on normalization failures for rigid
        // aliases; treat that as a failed attempt and retry.
        let mut tried: Vec<Ty<'tcx>> = Vec::new();
        let mut last_err: Option<String> = None;
        let envs = [self.typing_env(), ty::TypingEnv::fully_monomorphized()];
        for (attempt, env) in envs.iter().enumerate() {
            let unn = rustc_type_ir::set_aliases_to_non_rigid(self.tcx, ty);
            let normalized = match self
                .tcx
                .try_normalize_erasing_regions(*env, unn)
            {
                Ok(v) => v,
                Err(e) => {
                    if std::env::var_os("GLCC_DEBUG_MONO").is_some() {
                        eprintln!("normalize fallback for {ty:?}: {e:?}");
                    }
                    ty
                }
            };
            if tried.contains(&normalized) && attempt > 0 {
                continue;
            }
            tried.push(normalized);
            if let Some(l) = self.layout_cache.borrow().get(&normalized) {
                return Ok(*l);
            }
            let cx = LayoutCx { tcx: self.tcx, env: *env };
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                layout_of_ty(&cx, normalized)
            }));
            match res {
                Ok(Ok(layout)) => {
                    self.layout_cache.borrow_mut().insert(normalized, layout);
                    return Ok(layout);
                }
                Ok(Err(e)) => last_err = Some(e),
                Err(_) => {
                    last_err = Some(format!(
                        "layout of `{normalized}` panicked during normalization (attempt {attempt})"
                    ));
                }
            }
        }
        Err(last_err.unwrap_or_else(|| format!("layout of `{ty}` failed: unknown layout")))
    }

    /// Layout of field `i` of `layout` (rustc's own field logic:
    /// arrays, unions, enum tag/variant fields all handled there).
    pub fn field_layout(
        &self,
        layout: &TyAndLayout<'tcx>,
        i: usize,
    ) -> Result<TyAndLayout<'tcx>, String> {
        Ok(layout.field(&self.layout_cx(), i))
    }

    /// Fatal error with source context, in cg_cl style.
    pub fn fatal(&self, msg: impl std::fmt::Display) -> ! {
        self.tcx.dcx().fatal(format!("rustc_codegen_glcc: {msg}"))
    }
}
