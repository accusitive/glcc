use index_vec::IndexVec;
use smallvec::SmallVec;

use crate::debug::{DebugType, File, FunctionDebug, GlobalDebug, Location};
use crate::ty::{FloatKind, GepIndex, Signature, Ty, WasmGcHeapTy};

index_vec::define_index_type! {
    pub struct Value = u32;
    MAX_INDEX = i32::MAX as usize;
}

index_vec::define_index_type! {
    pub struct Inst = u32;
    MAX_INDEX = i32::MAX as usize;
}

index_vec::define_index_type! {
    pub struct Block = u32;
    MAX_INDEX = i32::MAX as usize;
}

index_vec::define_index_type! {
    pub struct Func = u32;
    MAX_INDEX = i32::MAX as usize;
}

index_vec::define_index_type! {
    pub struct Global = u32;
    MAX_INDEX = i32::MAX as usize;
}

index_vec::define_index_type! {
    pub struct Extern = u32;
    MAX_INDEX = i32::MAX as usize;
}

/// Compile-time known value. Integers carry their width so folding stays
/// exact, and `value` is always the bit pattern sign-extended to `i128`
/// (see [`Const::canonical`]); floats are raw bits with their kind.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Const {
    Int {
        bits: u32,
        value: i128,
    },
    Float {
        kind: FloatKind,
        bits: u128,
    },
    Null,
    Undef,
    /// All-zero image of the value's type. Only meaningful where a type
    /// is known (global initializers); `ty()` cannot recover it.
    Zero,
    /// Raw byte image, interpreted under the value's type (string
    /// literals, folded aggregate initializers). Same typing caveat.
    Bytes(Vec<u8>),
}

impl Const {
    /// Sign-extend an integer constant to its declared width so `value`
    /// denotes exactly the bit pattern's value: folds that shift or
    /// divide by sign would otherwise read a wide literal like
    /// `0x8000_0000_0000_0000` as a positive `i128`. `Bool` (one bit)
    /// keeps the 0/1 convention instead of the sign interpretation.
    pub fn canonical(self) -> Const {
        match self {
            Const::Int { bits, value } if bits > 1 && bits < 128 => {
                let truncated = value as u128 & ((1u128 << bits) - 1);
                let shift = 128 - bits;
                Const::Int {
                    bits,
                    value: ((truncated << shift) as i128) >> shift,
                }
            }
            other => other,
        }
    }

    pub fn ty(&self) -> Ty {
        match self {
            Const::Int { bits, .. } => {
                if *bits > crate::ty::MAX_SCALAR_INT_BITS {
                    Ty::WideInt { bits: *bits }
                } else {
                    Ty::int(*bits)
                }
            }
            Const::Float { kind, .. } => Ty::Float(*kind),
            Const::Null => Ty::ptr(Ty::Void),
            Const::Undef => Ty::Void,
            Const::Zero | Const::Bytes(_) => {
                panic!("zero/bytes constants need an explicit type")
            }
        }
    }
}

/// How a value came to exist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Def {
    Inst(Inst),
    Param(Block, u32),
    Const(Const),
}

/// One SSA value with its type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueData {
    pub ty: Ty,
    pub def: Def,
}

/// Debug-only provenance of a value a pass materialized in place of
/// another: what the replaced definition looked like and where it was.
#[derive(Debug, Clone)]
pub struct ValueOrigin {
    /// Which pass materialized the value ("sccp", "const-fold", ...).
    pub pass: &'static str,
    /// How the replaced definition rendered at fold time, e.g. "add %3 i32(1)".
    pub text: String,
    /// Source location of the replaced definition, if it had one.
    pub loc: Option<crate::debug::Location>,
}

/// Integer comparison predicates. Signedness is explicit per op.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IcmpPred {
    Eq,
    Ne,
    Ult,
    Ule,
    Ugt,
    Uge,
    Slt,
    Sle,
    Sgt,
    Sge,
}

/// Float comparison predicates, including unordered (NaN-aware) forms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FcmpPred {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Uno,
    Ord,
}

/// Memory-access flags. Extensible record so future properties
/// (ordering, non-temporal hints) ride the same path as today's
/// single flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MemFlags {
    /// C `volatile` access: passes must not eliminate, fold, forward
    /// through, or promote it away. Clif itself has no volatile memory
    /// flag (as of the pinned Cranelift), so lowering emits atomic
    /// memory ops for these to keep Cranelift's optimizer from eliding
    /// them.
    pub volatile: bool,
}

impl MemFlags {
    pub fn plain() -> Self {
        MemFlags { volatile: false }
    }

    pub fn vol() -> Self {
        MemFlags { volatile: true }
    }
}

/// One operand of an inline-asm block, in GCC numbering: outputs
/// first, then inputs.
#[derive(Debug, Clone)]
pub struct AsmOperand {
    /// Inputs: the value to place in the operand's register or slot.
    /// Outputs: the address the result is stored to.
    pub value: Value,
    /// Raw constraint text (`"="`/`"+"`/`"&"` prefix plus letters or a
    /// tie digit).
    pub constraint: String,
    /// Operand type: register load/store width and slot sizing follow
    /// it.
    pub ty: Ty,
    /// Input tied to this output index (`"0"`): the two share one
    /// location.
    pub tie: Option<u32>,
    /// `[name]` spelling, for `%[name]` template references.
    pub name: Option<String>,
}

/// One inline-asm block: template plus operands, clobbers, and
/// volatility. Lowering calls a generated wrapper
/// (`glcc_lower_cl::asm`), so the template never reaches the register
/// allocator.
#[derive(Debug, Clone)]
pub struct AsmBlock {
    pub template: String,
    /// GCC numbering: `operands[..outputs]` are outputs.
    pub operands: Vec<AsmOperand>,
    pub outputs: u32,
    pub clobbers: Vec<String>,
    /// `asm goto` label names, in selector order: the wrapper returns
    /// `0` for the fallthrough and `index + 1` when the template jumps
    /// to `labels[index]`.
    pub labels: Vec<String>,
    pub is_volatile: bool,
    /// Basic asm (no colon in the statement): the template passes
    /// through verbatim, with `%` literal and no operand substitution.
    pub is_basic: bool,
}

/// Non-terminator instruction. Each produces at most one value; memory and
/// calls carry their side effects implicitly.
#[derive(Debug, Clone)]
pub enum InstKind {
    Add(Value, Value),
    Sub(Value, Value),
    Mul(Value, Value),
    /// High half of a 64x64 widening multiply: `((a as u128 * b as u128) >> 64) as u64`
    /// (unsigned) / the signed equivalent. Native-only backends lower this
    /// with a single widening multiply; the wide-int legalizer builds
    /// multi-limb multiplies out of it.
    Umulh(Value, Value),
    Smulh(Value, Value),
    Udiv(Value, Value),
    Sdiv(Value, Value),
    Urem(Value, Value),
    Srem(Value, Value),
    And(Value, Value),
    Or(Value, Value),
    Xor(Value, Value),
    Shl(Value, Value),
    LShr(Value, Value),
    AShr(Value, Value),
    Neg(Value),
    Not(Value),
    FAdd(Value, Value),
    FSub(Value, Value),
    FMul(Value, Value),
    FDiv(Value, Value),
    FNeg(Value),
    Icmp {
        pred: IcmpPred,
        lhs: Value,
        rhs: Value,
    },
    Fcmp {
        pred: FcmpPred,
        lhs: Value,
        rhs: Value,
    },
    Trunc(Value),
    Zext(Value),
    Sext(Value),
    Bitcast(Value),
    SItoF(Value),
    UItoF(Value),
    SFtoI(Value),
    UFtoI(Value),
    Fptrunc(Value),
    Fpext(Value),
    PtrToInt(Value),
    IntToPtr(Value),
    Select {
        cond: Value,
        then_val: Value,
        else_val: Value,
    },
    Alloca {
        pointee: Ty,
        count: u64,
    },
    /// Runtime-sized stack allocation of `size` bytes (C `alloca`):
    /// the result is a `ptr` valid until the enclosing function
    /// returns. Unlike the static [`InstKind::Alloca`] above it is
    /// never promotable and always has side effects (it moves the
    /// stack pointer), so passes must keep and never hoist it.
    /// Backends without a stack-slot strategy lower it to a heap
    /// allocation instead.
    DynamicAlloca {
        size: Value,
    },
    Load {
        addr: Value,
        flags: MemFlags,
    },
    Store {
        addr: Value,
        val: Value,
        flags: MemFlags,
    },
    GetElementPtr {
        base: Value,
        indices: SmallVec<[GepIndex; 4]>,
    },
    ExtractValue {
        agg: Value,
        index: u32,
    },
    InsertValue {
        agg: Value,
        elem: Value,
        index: u32,
    },
    /// Broadcast one scalar to every lane of a [`Ty::Vector`].
    Splat(Value),
    /// Read lane `lane` of a vector back as a scalar of the lane type.
    /// The lane index is an immediate, like `ExtractValue`.
    ExtractLane {
        vec: Value,
        lane: u8,
    },
    /// Permute two vectors of one element type: lane `i` of the result
    /// is `lanes[i]` of the concatenated operands — an index below
    /// `lhs`'s lane count selects from `lhs`, otherwise from `rhs`
    /// (`lanes[i] - lhs.lanes`). A scalar `rhs` acts as a one-lane
    /// vector that every out-of-range index selects, so a prism
    /// swizzle store (`v.xy = 1.0f`) is one instruction. The result
    /// type is [`Ty::Vector`] with `lanes.len()` lanes.
    ShuffleVector {
        lhs: Value,
        rhs: Value,
        lanes: SmallVec<[u8; 8]>,
    },
    /// One SSSE3 packed-integer instruction over 128-bit vectors
    /// (`phaddw`, `pmaddubsw`, `pshufb`, `palignr`, ...): the x86
    /// intrinsics behind `<tmmintrin.h>`. Lane width and count come
    /// from the operand/result vector types; `imm` is the palignr
    /// bit count (0 for the other operations). Unary operations
    /// (`Abs`, `Sign`) carry no `rhs`. Backends without an SSSE3
    /// lowering expand it as lane compositions.
    Sssea {
        op: SsseaOp,
        lhs: Value,
        rhs: Option<Value>,
        imm: u32,
    },
    /// One SSE2 packed-integer instruction over 128-bit vectors
    /// (`paddsb`, `pminub`, `packsswb`, `pmaddwd`, `psadbw`,
    /// `punpcklwd`, `pshufd`, `pslldqi`, ...): the x86 intrinsics
    /// behind `<emmintrin.h>`. Lane width and count come from the
    /// operand types; `imm` is the shuffle selector or byte-shift
    /// count for the immediate forms (0 otherwise). `ByteShift`
    /// carries no `rhs`; the pack/madd/sad/multiply forms change
    /// the lane shape between operands and result.
    PackedInt {
        op: PackedIntOp,
        lhs: Value,
        rhs: Option<Value>,
        imm: u32,
    },
    /// One SSE4.1 packed instruction over 128-bit vectors
    /// (`ptest`, `roundps`, `pblendw`, `dpps`, `insertps`,
    /// `phminposuw`, `pmovsxbd`, `mpsadbw`, ...): the x86
    /// intrinsics behind `<smmintrin.h>`. Lane width/count come
    /// from the operand/result types; `imm` is the blend/dp/
    /// insertps/mpsadbw mask or the round mode (0 otherwise);
    /// `aux` is the blend-variable mask operand. Backends without
    /// an SSE4.1 lowering reject the operation.
    Sse41 {
        op: Sse41Op,
        lhs: Value,
        rhs: Option<Value>,
        aux: Option<Value>,
        imm: u32,
    },
    /// prism texture sample: `image` is defined by a `GlobalAddr` of a
    /// resource global (a `sampler2D`), `coord` a float vector. Pure
    /// — the shader cannot write a texture — so CSE/LICM hoist
    /// samples like any other value.
    SampleImage {
        image: Value,
        coord: Value,
    },
    /// Lane-wise float minimum / maximum (also scalar). `NaN`
    /// handling follows the target (the shader backends use the
    /// hardware instruction).
    Min {
        a: Value,
        b: Value,
    },
    Max {
        a: Value,
        b: Value,
    },
    Memcpy {
        dst: Value,
        src: Value,
        len: u64,
    },
    /// Fill `len` bytes at `dst` with `byte`. Unrolled at lowering like
    /// `Memcpy`; covers zero-initialization without a libc call.
    Memset {
        dst: Value,
        byte: u8,
        len: u64,
    },
    /// Address of a module function. Lowers to `func_addr`.
    FuncAddr {
        func: Func,
    },
    /// Address of an imported function. Lowers to `func_addr` on the import.
    ExternAddr {
        target: Extern,
    },
    /// Initialize a `va_list` from the current function's fixed
    /// arguments. The register save area and overflow base come from
    /// the function's own signature, so this needs no operands beyond
    /// the list address.
    VaStart {
        ap: Value,
    },
    /// Read the next variadic argument of the result type from a
    /// `va_list`, advancing it. Aggregates arrive in a fresh slot.
    VaArg {
        ap: Value,
    },
    /// Tear down a `va_list`. No code on any current target.
    VaEnd {
        ap: Value,
    },
    /// Copy one `va_list` object onto another.
    VaCopy {
        dst: Value,
        src: Value,
    },
    /// Address of a module global. Lowers to `symbol_value`.
    GlobalAddr {
        global: Global,
    },
    Call {
        callee: Func,
        args: SmallVec<[Value; 4]>,
    },
    /// Indirect call through a code address. The callee signature
    /// rides along for call lowering (per-call Clif signature, like
    /// foreign calls); variadic callees take the platform's indirect
    /// path there.
    CallIndirect {
        callee: Value,
        args: SmallVec<[Value; 4]>,
        sig: Signature,
    },
    /// Call to a function defined outside this module (C library,
    /// runtime helpers). Lowered to an imported symbol; variadic
    /// foreign calls take the platform's indirect path.
    CallExtern {
        target: Extern,
        args: SmallVec<[Value; 4]>,
    },
    /// `__builtin_await(fut)` (glcc async extension): suspend the
    /// enclosing coroutine until the future handle in `fut` completes,
    /// producing its result. Valid only inside a function whose
    /// `coroutine` flag is set; the coroutine pass rewrites every
    /// occurrence (poll loop, frame state save/restore) before codegen,
    /// so it must never reach `glcc_lower_cl`.
    Await {
        fut: Value,
    },
    /// Atomic load of a scalar. Orders are ignored (sequentially
    /// consistent, like the legacy backend).
    AtomicLoad {
        addr: Value,
    },
    /// Atomic store of a scalar value.
    AtomicStore {
        addr: Value,
        val: Value,
    },
    /// Atomic read-modify-write: returns the previous value.
    AtomicRmw {
        op: AtomicRmwOp,
        addr: Value,
        val: Value,
    },
    /// Atomic compare-and-swap: stores `replacement` iff `*addr` equals
    /// `expected`, and returns the previous value (compare it against
    /// `expected` for success).
    AtomicCas {
        addr: Value,
        expected: Value,
        replacement: Value,
    },
    /// Full memory fence.
    AtomicFence,
    /// WasmGC struct allocation: operands are the field values
    /// in field order; `ty` is the `Ty::WasmGcStruct` heap type
    /// and the result is a non-null reference to it. Wasm-only
    /// (other backends panic).
    WasmGcStructNew { ty: Ty, args: SmallVec<[Value; 4]> },
    /// WasmGC struct allocation with default field values.
    WasmGcStructNewDefault { ty: Ty },
    /// WasmGC struct field read (unpackaged storage types).
    WasmGcStructGet { obj: Value, field: u32 },
    /// WasmGC struct field read, sign-extended from packed storage.
    WasmGcStructGetS { obj: Value, field: u32 },
    /// WasmGC struct field read, zero-extended from packed storage.
    WasmGcStructGetU { obj: Value, field: u32 },
    /// WasmGC struct field write.
    WasmGcStructSet { obj: Value, field: u32, val: Value },
    /// WasmGC array allocation: operands are `[init, len]`
    /// (`init` pushed first); `elem` is the element type.
    WasmGcArrayNew { id: u32, elem: Ty, init: Value, len: Value },
    /// WasmGC array allocation with default elements; operand is
    /// the length.
    WasmGcArrayNewDefault { id: u32, elem: Ty, len: Value },
    /// WasmGC array allocation from `len` element operands in
    /// order.
    WasmGcArrayNewFixed { id: u32, elem: Ty, args: SmallVec<[Value; 8]> },
    /// WasmGC array length.
    WasmGcArrayLen { arr: Value },
    /// WasmGC array element read (unpackaged element types).
    WasmGcArrayGet { arr: Value, idx: Value },
    /// WasmGC array element read, sign-extended from packed storage.
    WasmGcArrayGetS { arr: Value, idx: Value },
    /// WasmGC array element read, zero-extended from packed storage.
    WasmGcArrayGetU { arr: Value, idx: Value },
    /// WasmGC array element write.
    WasmGcArraySet { arr: Value, idx: Value, val: Value },
    /// WasmGC null reference for `heap`.
    WasmGcRefNull { heap: WasmGcHeapTy },
    /// WasmGC null test (result compares equal to zero when null).
    WasmGcRefIsNull { val: Value },
    /// WasmGC type test against `heap` (result is 0/1).
    WasmGcRefTest { val: Value, heap: WasmGcHeapTy, nullable: bool },
    /// WasmGC type cast to `heap`; traps unless the operand's
    /// runtime type is a subtype (with `nullable`, null casts to
    /// null instead of trapping).
    WasmGcRefCast { val: Value, heap: WasmGcHeapTy, nullable: bool },
    /// WasmGC `array.fill`: operands `[arr, off, val, len]`.
    WasmGcArrayFill { arr: Value, off: Value, val: Value, len: Value },
    /// WasmGC `array.init_data`: copy `data` bytes into an array
    /// starting at `off` (length is the segment length, capped by
    /// the `len` operand at runtime).
    WasmGcArrayInitData { arr: Value, off: Value, src_off: Value, len: Value, data: Vec<u8> },
    /// WasmGC `array.init_elem`: copy `elems` function references
    /// into an array starting at `off`.
    WasmGcArrayInitElem { arr: Value, off: Value, src_off: Value, len: Value, elems: Vec<Func> },
    /// WasmGC `array.copy`: operands `[dst, dst_off, src,
    /// src_off, len]`.
    WasmGcArrayCopy { dst: Value, dst_off: Value, src: Value, src_off: Value, len: Value },
    /// WasmGC `ref.func`: a non-null function reference to a
    /// declared function (result `WasmGcRef(Func)`).
    WasmGcRefFunc { func: Func },
    /// WasmGC `ref.i31`: box an i32 into an i31ref.
    WasmGcRefI31 { val: Value },
    /// WasmGC `i31.get_s`: sign-extend an i31ref to i32.
    WasmGcI31GetS { val: Value },
    /// WasmGC `i31.get_u`: zero-extend an i31ref to i32.
    WasmGcI31GetU { val: Value },
    /// WasmGC `any.convert_extern`: anyref to externref.
    WasmGcAnyConvertExtern { val: Value },
    /// WasmGC `extern.convert_any`: externref to anyref.
    WasmGcExternConvertAny { val: Value },
    /// Inline assembler block. Operand values are the block's inputs
    /// and its outputs' addresses; the instruction is side-effecting
    /// and produces no value (outputs land in memory). Lowered as a
    /// call to a generated out-of-line wrapper, so the template never
    /// reaches the register allocator.
    InlineAsm {
        block: Box<AsmBlock>,
    },
    /// Address held in the frame pointer register (`__builtin_frame_address`
    /// level 0). The backend keeps the frame-pointer chain for functions
    /// containing it.
    GetFramePointer,
    /// Value of a named physical register (a C register variable,
    /// `register T x asm("tp")`): the backend reads the register the
    /// name denotes on its target. Opaque to optimization: the
    /// register may change across any call or write.
    ReadRegister { reg: String },
    /// Store `val` into a named physical register (the write half of
    /// a C register variable). Side-effecting.
    WriteRegister { reg: String, val: Value },
    /// Round a float up (`__builtin_ceil`).
    Ceil(Value),
    /// Round a float down (`__builtin_floor`).
    Floor(Value),
    /// Square root (`cabs` magnitudes lower through this).
    Sqrt(Value),
    /// Count leading zero bits at the operand width (`__builtin_clz*`).
    Clz(Value),
    /// Count trailing zero bits (`__builtin_ctz*`).
    Ctz(Value),
    /// Count set bits (`__builtin_popcount*`).
    Popcnt(Value),
    /// Reverse bytes (`__builtin_bswap*`).
    Bswap(Value),
    /// `llvm.eh.typeid.for`: the selector constant for a typeinfo global —
    /// its 1-based position in this function's type table (the union of the
    /// landing pads' clause lists, in source order; 0 is the cleanup
    /// selector). Folds to a constant.
    EhTypeId {
        typeinfo: Global,
    },
}

/// Which SSSE3 packed-integer operation an [`InstKind::Sssea`] computes.
/// The lane shape is read off the operand types: pairwise/absolute/sign
/// operations keep the operand type, `MaddUbs` maps byte lanes to
/// half-count word lanes, and `AlignR` works on `<2 x i64>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SsseaOp {
    /// `phaddw`/`phaddd`: adjacent lane pairs summed per operand half.
    HAdd,
    /// `phaddsw`: pairwise addition saturating to signed 16-bit lanes.
    HAddSat,
    /// `phsubw`/`phsubd`: adjacent lane pairs subtracted per operand half.
    HSub,
    /// `phsubsw`: pairwise subtraction saturating to signed 16-bit lanes.
    HSubSat,
    /// `pmaddubsw`: unsigned bytes of `lhs` times signed bytes of `rhs`,
    /// adjacent products summed and saturated to signed 16-bit lanes.
    MaddUbs,
    /// `pmulhrsw`: `(a * b + 1<<14) >> 15` per signed 16-bit lane.
    MulHrs,
    /// `pshufb`: byte lanes of `lhs` selected by `rhs` (a set index high
    /// bit selects zero).
    ShufB,
    /// `psign{b,w,d}`: each `lhs` lane passed, negated, or zeroed by the
    /// sign of the matching `rhs` lane.
    Sign,
    /// `pabs{b,w,d}`: absolute value per signed lane.
    Abs,
    /// `palignr`: `rhs` bytes followed by `lhs` bytes, shifted right by
    /// `imm`/8 bytes, zero-filled past the end.
    AlignR,
    /// `haddps` (`ps`) / `haddpd`: adjacent float lane pairs summed
    /// per operand half.
    FloatHAdd { ps: bool },
    /// `hsubps` / `hsubpd`: adjacent float lane pairs subtracted.
    FloatHSub { ps: bool },
    /// `addsubps` / `addsubpd`: even lanes subtracted, odd added.
    FloatAddSub { ps: bool },
    /// `movshdup` (`high`) / `movsldup`: each adjacent float pair's
    /// high (or low) lane duplicated.
    MovDup { high: bool },
}

/// Which pack saturation a [`PackedIntOp::Pack`] applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PackedPackKind {
    /// `packsswb`: signed 16-bit lanes to signed bytes.
    SignedByte,
    /// `packssdw`: signed 32-bit lanes to signed 16-bit lanes.
    SignedWord,
    /// `packuswb`: signed 16-bit lanes to unsigned bytes.
    UnsignedByte,
    /// `packusdw`: signed 32-bit lanes to unsigned 16-bit lanes.
    UnsignedWord,
}

/// Which 128-bit shuffle a [`PackedIntOp::Shuf`] performs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PackedShufMode {
    /// `pshufd`: two-bit selectors over the dwords.
    D,
    /// `pshuflw`: two-bit selectors over the low words.
    LowW,
    /// `pshufhw`: two-bit selectors over the high words.
    HighW,
}

/// Which SSE2 packed-integer operation a [`InstKind::PackedInt`]
/// computes. Lane shapes come from the operand types, except the
/// shape-changing forms noted on [`InstKind::PackedInt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PackedIntOp {
    /// `paddsb`/`paddsw` (signed) or `paddusb`/`paddusw` (unsigned).
    SatAdd { unsigned: bool },
    /// `psubsb`/`psubsw` or `psubusb`/`psubusw`.
    SatSub { unsigned: bool },
    /// `pminsw`/`pmaxsw` (signed) or `pminub`/`pmaxub` (unsigned).
    MinMax { min: bool, signed: bool },
    /// `pavgb`/`pavgw`: unsigned rounding average.
    Avg,
    /// `packsswb`/`packssdw`/`packuswb`.
    Pack { kind: PackedPackKind },
    /// `pmulhw` (signed) or `pmulhuw` (unsigned): high halves.
    MulHi { signed: bool },
    /// `pmaddwd`: adjacent i16 products summed into i32 lanes.
    Madd,
    /// `pmuludq`: even dwords multiplied into i64 lanes.
    MulLoDq,
    /// `pmuldq`: even signed dwords multiplied into i64 lanes.
    MulDq,
    /// `psadbw`: absolute byte differences summed per 8-byte block.
    Sad,
    /// `punpck{h,l}*`: lane interleave of the operands' halves.
    Unpck { high: bool },
    /// `pshufd`/`pshuflw`/`pshufhw` with the `imm` selector.
    Shuf { mode: PackedShufMode },
    /// `pslldqi`/`psrldqi`: whole-vector shift by `imm` bytes.
    ByteShift { left: bool },
}

impl PackedIntOp {
    /// The operation's spelling after `packed.` in MIR text.
    pub fn name(self) -> &'static str {
        match self {
            PackedIntOp::SatAdd { unsigned: false } => "satadd.s",
            PackedIntOp::SatAdd { unsigned: true } => "satadd.u",
            PackedIntOp::SatSub { unsigned: false } => "satsub.s",
            PackedIntOp::SatSub { unsigned: true } => "satsub.u",
            PackedIntOp::MinMax { min: true, signed: true } => "min.s",
            PackedIntOp::MinMax { min: true, signed: false } => "min.u",
            PackedIntOp::MinMax { min: false, signed: true } => "max.s",
            PackedIntOp::MinMax { min: false, signed: false } => "max.u",
            PackedIntOp::Avg => "avg",
            PackedIntOp::Pack { kind: PackedPackKind::SignedByte } => "packsswb",
            PackedIntOp::Pack { kind: PackedPackKind::SignedWord } => "packssdw",
            PackedIntOp::Pack {
                kind: PackedPackKind::UnsignedByte,
            } => "packuswb",
            PackedIntOp::Pack {
                kind: PackedPackKind::UnsignedWord,
            } => "packusdw",
            PackedIntOp::MulHi { signed: true } => "mulhi.s",
            PackedIntOp::MulHi { signed: false } => "mulhi.u",
            PackedIntOp::Madd => "madd",
            PackedIntOp::MulLoDq => "muludq",
            PackedIntOp::MulDq => "muldq",
            PackedIntOp::Sad => "sad",
            PackedIntOp::Unpck { high: true } => "unpckh",
            PackedIntOp::Unpck { high: false } => "unpckl",
            PackedIntOp::Shuf { mode: PackedShufMode::D } => "shufd",
            PackedIntOp::Shuf { mode: PackedShufMode::LowW } => "shuflw",
            PackedIntOp::Shuf { mode: PackedShufMode::HighW } => "shufhw",
            PackedIntOp::ByteShift { left: true } => "slldq",
            PackedIntOp::ByteShift { left: false } => "srldq",
        }
    }

    /// The operation spelled `name` in MIR text, if any.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "satadd.s" => PackedIntOp::SatAdd { unsigned: false },
            "satadd.u" => PackedIntOp::SatAdd { unsigned: true },
            "satsub.s" => PackedIntOp::SatSub { unsigned: false },
            "satsub.u" => PackedIntOp::SatSub { unsigned: true },
            "min.s" => PackedIntOp::MinMax { min: true, signed: true },
            "min.u" => PackedIntOp::MinMax { min: true, signed: false },
            "max.s" => PackedIntOp::MinMax { min: false, signed: true },
            "max.u" => PackedIntOp::MinMax { min: false, signed: false },
            "avg" => PackedIntOp::Avg,
            "packsswb" => PackedIntOp::Pack { kind: PackedPackKind::SignedByte },
            "packssdw" => PackedIntOp::Pack { kind: PackedPackKind::SignedWord },
            "packuswb" => PackedIntOp::Pack {
                kind: PackedPackKind::UnsignedByte,
            },
            "packusdw" => PackedIntOp::Pack {
                kind: PackedPackKind::UnsignedWord,
            },
            "mulhi.s" => PackedIntOp::MulHi { signed: true },
            "mulhi.u" => PackedIntOp::MulHi { signed: false },
            "madd" => PackedIntOp::Madd,
            "muludq" => PackedIntOp::MulLoDq,
            "muldq" => PackedIntOp::MulDq,
            "sad" => PackedIntOp::Sad,
            "unpckh" => PackedIntOp::Unpck { high: true },
            "unpckl" => PackedIntOp::Unpck { high: false },
            "shufd" => PackedIntOp::Shuf { mode: PackedShufMode::D },
            "shuflw" => PackedIntOp::Shuf { mode: PackedShufMode::LowW },
            "shufhw" => PackedIntOp::Shuf { mode: PackedShufMode::HighW },
            "slldq" => PackedIntOp::ByteShift { left: true },
            "srldq" => PackedIntOp::ByteShift { left: false },
            _ => return None,
        })
    }
}

/// Which SSE4.1 operation a [`InstKind::Sse41`] computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sse41Op {
    /// `ptestz`: 1 if `lhs & rhs == 0`.
    TestZ,
    /// `ptestc`: 1 if `rhs & ~lhs == 0`.
    TestC,
    /// `ptestnzc`: 1 if `lhs & rhs != 0` and `rhs & ~lhs != 0`
    /// (`!ZF && !CF`).
    TestNzC,
    /// `roundps`: round every float lane by the `imm` mode.
    RoundPs,
    /// `roundpd`: round every double lane by the `imm` mode.
    RoundPd,
    /// `roundss`: round lane 0 of `rhs`, keep `lhs`'s other lanes.
    RoundSs,
    /// `roundsd`: round lane 0 of `rhs`, keep `lhs`'s other lanes.
    RoundSd,
    /// `pblendw`: select 16-bit lanes of `rhs` by the `imm` mask.
    BlendImmW,
    /// `blendps`: select float lanes of `rhs` by the `imm` mask.
    BlendImmPs,
    /// `blendpd`: select double lanes of `rhs` by the `imm` mask.
    BlendImmPd,
    /// `pblendvb`: select byte lanes by the sign bits of `aux`.
    BlendVarB,
    /// `blendvps`: select float lanes by the sign bits of `aux`.
    BlendVarPs,
    /// `blendvpd`: select double lanes by the sign bits of `aux`.
    BlendVarPd,
    /// `dpps`: dot product of selected lane products, summed per
    /// result lane, with the `imm` zeroing mask.
    DpPs,
    /// `dppd`: the double form of `dpps`.
    DpPd,
    /// `insertps`: lane `imm >> 6 & 3` of `rhs` into lane
    /// `imm >> 4 & 3` of `lhs`, zeroing lanes named by `imm & 15`.
    InsertPs,
    /// `phminposuw`: minimum unsigned word lane and its index.
    MinPosU16,
    /// `pmovsx*`/`pmovzx*`: the low `src_bits` lanes of `lhs`
    /// widened to `dst_bits` lanes (signed or zero extension).
    PmovExt { signed: bool, src_bits: u8, dst_bits: u8 },
    /// `mpsadbw`: per-group absolute-difference sums of 4-byte
    /// windows of `rhs` at the offsets in `imm` against `lhs`.
    MpsAdBw,
    /// `aesenc`: one AES encryption round.
    AesEnc,
    /// `aesdec`: one AES decryption round.
    AesDec,
    /// `aesenclast`: the final AES encryption round.
    AesEncLast,
    /// `aesdeclast`: the final AES decryption round.
    AesDecLast,
    /// `aesimc`: InvMixColumns of a round key.
    AesImc,
    /// `aeskeygenassist`: key-expansion round-constant selection
    /// by the `imm` operand.
    AesKeyGenAssist,
    /// A `pcmpistr`/`pcmpestr` string compare: `lhs` is the
    /// pattern, `rhs` the text, `aux` (explicit-length forms) the
    /// packed element counts as a `<2 x i64>`, and `imm` the
    /// comparison control byte. `m_form` selects the mask result
    /// over the index/flag result; `flag` (0=index, 1=all,
    /// 2=carry, 3=overflow, 4=sign, 5=zero) the extracted quantity
    /// for the non-mask forms.
    PcmpStr { estr: bool, m_form: bool, flag: u8 },
}

impl Sse41Op {
    /// The operation's spelling after `sse41.` in MIR text.
    pub fn name(self) -> &'static str {
        match self {
            Sse41Op::TestZ => "testz",
            Sse41Op::TestC => "testc",
            Sse41Op::TestNzC => "testnzc",
            Sse41Op::RoundPs => "roundps",
            Sse41Op::RoundPd => "roundpd",
            Sse41Op::RoundSs => "roundss",
            Sse41Op::RoundSd => "roundsd",
            Sse41Op::BlendImmW => "blendw",
            Sse41Op::BlendImmPs => "blendps",
            Sse41Op::BlendImmPd => "blendpd",
            Sse41Op::BlendVarB => "blendvb",
            Sse41Op::BlendVarPs => "blendvps",
            Sse41Op::BlendVarPd => "blendvpd",
            Sse41Op::DpPs => "dpps",
            Sse41Op::DpPd => "dppd",
            Sse41Op::InsertPs => "insertps",
            Sse41Op::MinPosU16 => "phminposuw",
            Sse41Op::MpsAdBw => "mpsadbw",
            Sse41Op::AesEnc => "aesenc",
            Sse41Op::AesDec => "aesdec",
            Sse41Op::AesEncLast => "aesenclast",
            Sse41Op::AesDecLast => "aesdeclast",
            Sse41Op::AesImc => "aesimc",
            Sse41Op::AesKeyGenAssist => "aeskeygenassist",
            Sse41Op::PcmpStr { estr, m_form, flag } => match (estr, m_form, flag) {
                (false, true, _) => "pcmpistrm",
                (false, false, 0) => "pcmpistri",
                (false, false, 1) => "pcmpistria",
                (false, false, 2) => "pcmpistric",
                (false, false, 3) => "pcmpistrio",
                (false, false, 4) => "pcmpistris",
                (false, false, _) => "pcmpistriz",
                (true, true, _) => "pcmpestrm",
                (true, false, 0) => "pcmpestri",
                (true, false, 1) => "pcmpestria",
                (true, false, 2) => "pcmpestric",
                (true, false, 3) => "pcmpestrio",
                (true, false, 4) => "pcmpestris",
                _ => "pcmpestriz",
            },
            Sse41Op::PmovExt { signed, src_bits, dst_bits } => match (signed, src_bits, dst_bits) {
                (true, 8, 16) => "pmovsxbw",
                (true, 8, 32) => "pmovsxbd",
                (true, 8, 64) => "pmovsxbq",
                (true, 16, 32) => "pmovsxwd",
                (true, 16, 64) => "pmovsxwq",
                (true, 32, 64) => "pmovsxdq",
                (false, 8, 16) => "pmovzxbw",
                (false, 8, 32) => "pmovzxbd",
                (false, 8, 64) => "pmovzxbq",
                (false, 16, 32) => "pmovzxwd",
                (false, 16, 64) => "pmovzxwq",
                (false, 32, 64) => "pmovzxdq",
                _ => "pmovext",
            },
        }
    }

    /// The operation spelled `name` in MIR text, if any.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "testz" => Sse41Op::TestZ,
            "testc" => Sse41Op::TestC,
            "testnzc" => Sse41Op::TestNzC,
            "roundps" => Sse41Op::RoundPs,
            "roundpd" => Sse41Op::RoundPd,
            "roundss" => Sse41Op::RoundSs,
            "roundsd" => Sse41Op::RoundSd,
            "blendw" => Sse41Op::BlendImmW,
            "blendps" => Sse41Op::BlendImmPs,
            "blendpd" => Sse41Op::BlendImmPd,
            "blendvb" => Sse41Op::BlendVarB,
            "blendvps" => Sse41Op::BlendVarPs,
            "blendvpd" => Sse41Op::BlendVarPd,
            "dpps" => Sse41Op::DpPs,
            "dppd" => Sse41Op::DpPd,
            "insertps" => Sse41Op::InsertPs,
            "phminposuw" => Sse41Op::MinPosU16,
            "mpsadbw" => Sse41Op::MpsAdBw,
            "aesenc" => Sse41Op::AesEnc,
            "aesdec" => Sse41Op::AesDec,
            "aesenclast" => Sse41Op::AesEncLast,
            "aesdeclast" => Sse41Op::AesDecLast,
            "aesimc" => Sse41Op::AesImc,
            "aeskeygenassist" => Sse41Op::AesKeyGenAssist,
            "pcmpistrm" => Sse41Op::PcmpStr {
                estr: false,
                m_form: true,
                flag: 0,
            },
            "pcmpistri" => Sse41Op::PcmpStr {
                estr: false,
                m_form: false,
                flag: 0,
            },
            "pcmpistria" => Sse41Op::PcmpStr {
                estr: false,
                m_form: false,
                flag: 1,
            },
            "pcmpistric" => Sse41Op::PcmpStr {
                estr: false,
                m_form: false,
                flag: 2,
            },
            "pcmpistrio" => Sse41Op::PcmpStr {
                estr: false,
                m_form: false,
                flag: 3,
            },
            "pcmpistris" => Sse41Op::PcmpStr {
                estr: false,
                m_form: false,
                flag: 4,
            },
            "pcmpistriz" => Sse41Op::PcmpStr {
                estr: false,
                m_form: false,
                flag: 5,
            },
            "pcmpestrm" => Sse41Op::PcmpStr {
                estr: true,
                m_form: true,
                flag: 0,
            },
            "pcmpestri" => Sse41Op::PcmpStr {
                estr: true,
                m_form: false,
                flag: 0,
            },
            "pcmpestria" => Sse41Op::PcmpStr {
                estr: true,
                m_form: false,
                flag: 1,
            },
            "pcmpestric" => Sse41Op::PcmpStr {
                estr: true,
                m_form: false,
                flag: 2,
            },
            "pcmpestrio" => Sse41Op::PcmpStr {
                estr: true,
                m_form: false,
                flag: 3,
            },
            "pcmpestris" => Sse41Op::PcmpStr {
                estr: true,
                m_form: false,
                flag: 4,
            },
            "pcmpestriz" => Sse41Op::PcmpStr {
                estr: true,
                m_form: false,
                flag: 5,
            },
            "pmovsxbw" => Sse41Op::PmovExt {
                signed: true,
                src_bits: 8,
                dst_bits: 16,
            },
            "pmovsxbd" => Sse41Op::PmovExt {
                signed: true,
                src_bits: 8,
                dst_bits: 32,
            },
            "pmovsxbq" => Sse41Op::PmovExt {
                signed: true,
                src_bits: 8,
                dst_bits: 64,
            },
            "pmovsxwd" => Sse41Op::PmovExt {
                signed: true,
                src_bits: 16,
                dst_bits: 32,
            },
            "pmovsxwq" => Sse41Op::PmovExt {
                signed: true,
                src_bits: 16,
                dst_bits: 64,
            },
            "pmovsxdq" => Sse41Op::PmovExt {
                signed: true,
                src_bits: 32,
                dst_bits: 64,
            },
            "pmovzxbw" => Sse41Op::PmovExt {
                signed: false,
                src_bits: 8,
                dst_bits: 16,
            },
            "pmovzxbd" => Sse41Op::PmovExt {
                signed: false,
                src_bits: 8,
                dst_bits: 32,
            },
            "pmovzxbq" => Sse41Op::PmovExt {
                signed: false,
                src_bits: 8,
                dst_bits: 64,
            },
            "pmovzxwd" => Sse41Op::PmovExt {
                signed: false,
                src_bits: 16,
                dst_bits: 32,
            },
            "pmovzxwq" => Sse41Op::PmovExt {
                signed: false,
                src_bits: 16,
                dst_bits: 64,
            },
            "pmovzxdq" => Sse41Op::PmovExt {
                signed: false,
                src_bits: 32,
                dst_bits: 64,
            },
            _ => return None,
        })
    }

    /// Whether the operation reads a second vector operand (`rhs`).
    pub fn takes_rhs(self) -> bool {
        !matches!(
            self,
            Sse41Op::RoundPs | Sse41Op::RoundPd | Sse41Op::MinPosU16 | Sse41Op::PmovExt { .. } | Sse41Op::AesImc | Sse41Op::AesKeyGenAssist
        )
    }

    /// Whether the operation reads a mask operand (`aux`).
    pub fn takes_aux(self) -> bool {
        matches!(self, Sse41Op::BlendVarB | Sse41Op::BlendVarPs | Sse41Op::BlendVarPd | Sse41Op::PcmpStr { estr: true, .. })
    }

    /// Whether the operation takes the trailing `imm` operand.
    pub fn takes_imm(self) -> bool {
        matches!(
            self,
            Sse41Op::RoundPs
                | Sse41Op::RoundPd
                | Sse41Op::RoundSs
                | Sse41Op::RoundSd
                | Sse41Op::BlendImmW
                | Sse41Op::BlendImmPs
                | Sse41Op::BlendImmPd
                | Sse41Op::DpPs
                | Sse41Op::DpPd
                | Sse41Op::InsertPs
                | Sse41Op::MpsAdBw
                | Sse41Op::AesKeyGenAssist
                | Sse41Op::PcmpStr { .. }
        )
    }
}

impl SsseaOp {
    /// The operation's spelling after `sssea.` in MIR text.
    pub fn name(self) -> &'static str {
        match self {
            SsseaOp::HAdd => "hadd",
            SsseaOp::HAddSat => "haddsat",
            SsseaOp::HSub => "hsub",
            SsseaOp::HSubSat => "hsubsat",
            SsseaOp::MaddUbs => "maddubs",
            SsseaOp::MulHrs => "mulhrs",
            SsseaOp::ShufB => "shufb",
            SsseaOp::Sign => "sign",
            SsseaOp::Abs => "abs",
            SsseaOp::AlignR => "alignr",
            SsseaOp::FloatHAdd { ps: true } => "haddps",
            SsseaOp::FloatHAdd { ps: false } => "haddpd",
            SsseaOp::FloatHSub { ps: true } => "hsubps",
            SsseaOp::FloatHSub { ps: false } => "hsubpd",
            SsseaOp::FloatAddSub { ps: true } => "addsubps",
            SsseaOp::FloatAddSub { ps: false } => "addsubpd",
            SsseaOp::MovDup { high: true } => "movshdup",
            SsseaOp::MovDup { high: false } => "movsldup",
        }
    }

    /// The operation spelled `name` in MIR text, if any.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "hadd" => SsseaOp::HAdd,
            "haddsat" => SsseaOp::HAddSat,
            "hsub" => SsseaOp::HSub,
            "hsubsat" => SsseaOp::HSubSat,
            "maddubs" => SsseaOp::MaddUbs,
            "mulhrs" => SsseaOp::MulHrs,
            "shufb" => SsseaOp::ShufB,
            "sign" => SsseaOp::Sign,
            "abs" => SsseaOp::Abs,
            "alignr" => SsseaOp::AlignR,
            "haddps" => SsseaOp::FloatHAdd { ps: true },
            "haddpd" => SsseaOp::FloatHAdd { ps: false },
            "hsubps" => SsseaOp::FloatHSub { ps: true },
            "hsubpd" => SsseaOp::FloatHSub { ps: false },
            "addsubps" => SsseaOp::FloatAddSub { ps: true },
            "addsubpd" => SsseaOp::FloatAddSub { ps: false },
            "movshdup" => SsseaOp::MovDup { high: true },
            "movsldup" => SsseaOp::MovDup { high: false },
            _ => return None,
        })
    }
}

/// Atomic read-modify-write operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomicRmwOp {
    Add,
    Sub,
    And,
    Nand,
    Or,
    Xor,
    Xchg,
    Umin,
    Umax,
    Smin,
    Smax,
}

impl InstKind {
    /// Call `f` for every operand without allocating, for hot use-counting.
    pub fn for_each_operand(&self, f: &mut impl FnMut(Value)) {
        match self {
            InstKind::Add(a, b)
            | InstKind::Sub(a, b)
            | InstKind::Mul(a, b)
            | InstKind::Umulh(a, b)
            | InstKind::Smulh(a, b)
            | InstKind::Udiv(a, b)
            | InstKind::Sdiv(a, b)
            | InstKind::Urem(a, b)
            | InstKind::Srem(a, b)
            | InstKind::And(a, b)
            | InstKind::Or(a, b)
            | InstKind::Xor(a, b)
            | InstKind::Shl(a, b)
            | InstKind::LShr(a, b)
            | InstKind::AShr(a, b)
            | InstKind::FAdd(a, b)
            | InstKind::FSub(a, b)
            | InstKind::FMul(a, b)
            | InstKind::FDiv(a, b) => {
                f(*a);
                f(*b);
            }
            InstKind::Neg(a)
            | InstKind::Not(a)
            | InstKind::FNeg(a)
            | InstKind::Trunc(a)
            | InstKind::Zext(a)
            | InstKind::Sext(a)
            | InstKind::Bitcast(a)
            | InstKind::SItoF(a)
            | InstKind::UItoF(a)
            | InstKind::SFtoI(a)
            | InstKind::UFtoI(a)
            | InstKind::Fptrunc(a)
            | InstKind::Fpext(a)
            | InstKind::PtrToInt(a)
            | InstKind::IntToPtr(a)
            | InstKind::Ceil(a)
            | InstKind::Floor(a)
            | InstKind::Sqrt(a)
            | InstKind::Clz(a)
            | InstKind::Ctz(a)
            | InstKind::Popcnt(a)
            | InstKind::Bswap(a)
            | InstKind::Splat(a)
            | InstKind::ExtractLane { vec: a, .. } => f(*a),
            InstKind::ShuffleVector { lhs, rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            InstKind::Sssea { lhs, rhs, .. } | InstKind::PackedInt { lhs, rhs, .. } => {
                f(*lhs);
                if let Some(rhs) = rhs {
                    f(*rhs);
                }
            }
            InstKind::Sse41 { lhs, rhs, aux, .. } => {
                f(*lhs);
                if let Some(rhs) = rhs {
                    f(*rhs);
                }
                if let Some(aux) = aux {
                    f(*aux);
                }
            }
            InstKind::SampleImage { image, coord } => {
                f(*image);
                f(*coord);
            }
            InstKind::Min { a, b } | InstKind::Max { a, b } => {
                f(*a);
                f(*b);
            }
            InstKind::Icmp { lhs, rhs, .. } | InstKind::Fcmp { lhs, rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            InstKind::Select { cond, then_val, else_val } => {
                f(*cond);
                f(*then_val);
                f(*else_val);
            }
            InstKind::Alloca { .. } => {}
            InstKind::DynamicAlloca { size } => f(*size),
            InstKind::Load { addr, .. } => f(*addr),
            InstKind::Store { addr, val, .. } => {
                f(*addr);
                f(*val);
            }
            InstKind::GetElementPtr { base, indices } => {
                f(*base);
                for idx in indices.iter() {
                    if let GepIndex::Index(v) = idx {
                        f(*v);
                    }
                }
            }
            InstKind::ExtractValue { agg, .. } => f(*agg),
            InstKind::InsertValue { agg, elem, .. } => {
                f(*agg);
                f(*elem);
            }
            InstKind::Memcpy { dst, src, .. } => {
                f(*dst);
                f(*src);
            }
            InstKind::Memset { dst, .. } => f(*dst),
            InstKind::FuncAddr { .. } | InstKind::ExternAddr { .. } | InstKind::EhTypeId { .. } => {}
            InstKind::VaStart { ap } | InstKind::VaArg { ap } | InstKind::VaEnd { ap } => f(*ap),
            InstKind::VaCopy { dst, src } => {
                f(*dst);
                f(*src);
            }
            InstKind::GlobalAddr { .. } => {}
            InstKind::Call { args, .. } | InstKind::CallExtern { args, .. } => {
                for &a in args.iter() {
                    f(a);
                }
            }
            InstKind::Await { fut } => f(*fut),
            InstKind::CallIndirect { callee, args, .. } => {
                f(*callee);
                for &a in args.iter() {
                    f(a);
                }
            }
            InstKind::AtomicLoad { addr } => f(*addr),
            InstKind::AtomicStore { addr, val } => {
                f(*addr);
                f(*val);
            }
            InstKind::AtomicRmw { addr, val, .. } => {
                f(*addr);
                f(*val);
            }
            InstKind::AtomicCas { addr, expected, replacement } => {
                f(*addr);
                f(*expected);
                f(*replacement);
            }
            InstKind::WasmGcStructNew { args, .. } => {
                for &a in args.iter() {
                    f(a);
                }
            }
            InstKind::WasmGcStructNewDefault { .. } => {}
            InstKind::WasmGcStructGet { obj, .. } | InstKind::WasmGcStructGetS { obj, .. } | InstKind::WasmGcStructGetU { obj, .. } => {
                f(*obj);
            }
            InstKind::WasmGcStructSet { obj, val, .. } => {
                f(*obj);
                f(*val);
            }
            InstKind::WasmGcArrayNew { init, len, .. } => {
                f(*init);
                f(*len);
            }
            InstKind::WasmGcArrayNewDefault { len, .. } => f(*len),
            InstKind::WasmGcArrayNewFixed { args, .. } => {
                for &a in args.iter() {
                    f(a);
                }
            }
            InstKind::WasmGcArrayLen { arr } => f(*arr),
            InstKind::WasmGcArrayGet { arr, idx } | InstKind::WasmGcArrayGetS { arr, idx } | InstKind::WasmGcArrayGetU { arr, idx } => {
                f(*arr);
                f(*idx);
            }
            InstKind::WasmGcArraySet { arr, idx, val } => {
                f(*arr);
                f(*idx);
                f(*val);
            }
            InstKind::WasmGcRefNull { .. } => {}
            InstKind::WasmGcRefIsNull { val } => f(*val),
            InstKind::WasmGcRefTest { val, .. } => f(*val),
            InstKind::WasmGcRefCast { val, .. } => f(*val),
            InstKind::WasmGcArrayFill { arr, off, val, len } => {
                f(*arr);
                f(*off);
                f(*val);
                f(*len);
            }
            InstKind::WasmGcArrayCopy { dst, dst_off, src, src_off, len } => {
                f(*dst);
                f(*dst_off);
                f(*src);
                f(*src_off);
                f(*len);
            }
            InstKind::WasmGcRefFunc { .. } => {}
            InstKind::WasmGcRefI31 { val } => f(*val),
            InstKind::WasmGcI31GetS { val } => f(*val),
            InstKind::WasmGcI31GetU { val } => f(*val),
            InstKind::WasmGcAnyConvertExtern { val } => f(*val),
            InstKind::WasmGcExternConvertAny { val } => f(*val),
            InstKind::WasmGcArrayInitData { arr, off, src_off, len, .. } => {
                f(*arr);
                f(*off);
                f(*src_off);
                f(*len);
            }
            InstKind::WasmGcArrayInitElem { arr, off, src_off, len, .. } => {
                f(*arr);
                f(*off);
                f(*src_off);
                f(*len);
            }
            InstKind::InlineAsm { block } => {
                for operand in &block.operands {
                    f(operand.value);
                }
            }
            InstKind::AtomicFence | InstKind::GetFramePointer | InstKind::ReadRegister { .. } => {}
            InstKind::WriteRegister { val, .. } => f(*val),
        }
    }

    /// Operands read by this instruction, for use-counting and display.
    pub fn operands(&self) -> SmallVec<[Value; 4]> {
        let mut out = SmallVec::new();
        self.for_each_operand(&mut |v| out.push(v));
        out
    }

    /// Pure when removing it cannot change observable behavior: no memory
    /// access, no calls, no potentially trapping arithmetic (division,
    /// float-to-int conversion). The `Va*` state machine walks its argument
    /// list on every operation, so it is not pure even though it touches no
    /// user memory.
    pub fn is_pure(&self) -> bool {
        matches!(
            self,
            InstKind::Add(..)
                | InstKind::Sub(..)
                | InstKind::Mul(..)
                | InstKind::Umulh(..)
                | InstKind::Smulh(..)
                | InstKind::And(..)
                | InstKind::Or(..)
                | InstKind::Xor(..)
                | InstKind::Shl(..)
                | InstKind::LShr(..)
                | InstKind::AShr(..)
                | InstKind::Neg(_)
                | InstKind::Not(_)
                | InstKind::FAdd(..)
                | InstKind::FSub(..)
                | InstKind::FMul(..)
                | InstKind::FDiv(..)
                | InstKind::FNeg(_)
                | InstKind::Icmp { .. }
                | InstKind::Fcmp { .. }
                | InstKind::Trunc(_)
                | InstKind::Zext(_)
                | InstKind::Sext(_)
                | InstKind::Bitcast(_)
                | InstKind::SItoF(_)
                | InstKind::UItoF(_)
                | InstKind::Fptrunc(_)
                | InstKind::Fpext(_)
                | InstKind::PtrToInt(_)
                | InstKind::IntToPtr(_)
                | InstKind::Ceil(_)
                | InstKind::Floor(_)
                | InstKind::Sqrt(_)
                | InstKind::Clz(_)
                | InstKind::Ctz(_)
                | InstKind::Popcnt(_)
                | InstKind::Bswap(_)
                | InstKind::Select { .. }
                | InstKind::GetFramePointer
                | InstKind::ReadRegister { .. }
                | InstKind::GlobalAddr { .. }
                | InstKind::FuncAddr { .. }
                | InstKind::ExternAddr { .. }
                | InstKind::GetElementPtr { .. }
                | InstKind::ExtractValue { .. }
                | InstKind::InsertValue { .. }
                | InstKind::Splat(_)
                | InstKind::ExtractLane { .. }
                | InstKind::ShuffleVector { .. }
                | InstKind::Sssea { .. }
                | InstKind::PackedInt { .. }
                | InstKind::Sse41 { .. }
                | InstKind::SampleImage { .. }
                | InstKind::Min { .. }
                | InstKind::Max { .. }
                | InstKind::EhTypeId { .. }
                | InstKind::WasmGcStructGet { .. }
                | InstKind::WasmGcStructGetS { .. }
                | InstKind::WasmGcStructGetU { .. }
                | InstKind::WasmGcArrayLen { .. }
                | InstKind::WasmGcArrayGet { .. }
                | InstKind::WasmGcArrayGetS { .. }
                | InstKind::WasmGcArrayGetU { .. }
                | InstKind::WasmGcRefNull { .. }
                | InstKind::WasmGcRefIsNull { .. }
                | InstKind::WasmGcRefTest { .. }
                | InstKind::WasmGcRefFunc { .. }
                | InstKind::WasmGcRefI31 { .. }
                | InstKind::WasmGcI31GetS { .. }
                | InstKind::WasmGcI31GetU { .. }
                | InstKind::WasmGcAnyConvertExtern { .. }
                | InstKind::WasmGcExternConvertAny { .. }
        )
    }
}

/// Block terminator. Branches carry arguments for the target block params,
/// mirroring Cranelift so lowering is a direct transcription.
#[derive(Debug, Clone)]
pub enum Terminator {
    Br {
        dest: Block,
        args: SmallVec<[Value; 4]>,
    },
    CondBr {
        cond: Value,
        then_block: Block,
        else_block: Block,
        then_args: SmallVec<[Value; 4]>,
        else_args: SmallVec<[Value; 4]>,
    },
    Switch {
        scrutinee: Value,
        cases: Vec<(i128, Block)>,
        default: Block,
    },
    /// A call that can unwind (inside a live EH scope): normal return goes
    /// to `normal` with the call's results as its block params, an
    /// exceptional return lands in `unwind` (a `.lpad` block) with the
    /// unwinder's two payload values as its params. Plain `Call` means the
    /// callee does not throw.
    Invoke {
        callee: InvokeCallee,
        args: SmallVec<[Value; 4]>,
        /// Callee signature, carried for lowering like `CallIndirect`.
        sig: Signature,
        normal: Block,
        normal_args: SmallVec<[Value; 4]>,
        unwind: Block,
    },
    Return {
        val: Option<Value>,
    },
    /// Leave the function with an in-flight exception (`landingpad` +
    /// LLVM `resume`): lowered to `_Unwind_Resume(exn)` (noreturn).
    Resume {
        exn: Value,
        /// The selector; unused by lowering today but carried so rethrow
        /// paths can distinguish cleanup pads later.
        sel: Value,
    },
    /// WasmGC `br_on_cast`/`br_on_cast_fail`: test `val` against
    /// `heap`; on the matching edge go to `target` with `target_args`
    /// (whose first entry is the refined reference; lowering replaces
    /// it with the tested-and-refined stack value), on the other edge
    /// fall through to `fallthrough` with `fallthrough_args`.
    /// `on_success` selects which outcome branches to `target`
    /// (true: `br_on_cast`, false: `br_on_cast_fail`). Wasm-only;
    /// other backends panic.
    BrOnCast {
        val: Value,
        heap: WasmGcHeapTy,
        nullable: bool,
        on_success: bool,
        target: Block,
        target_args: SmallVec<[Value; 4]>,
        fallthrough: Block,
        fallthrough_args: SmallVec<[Value; 4]>,
    },
    Unreachable,
}

/// Target of an [`Terminator::Invoke`], mirroring the three call spellings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvokeCallee {
    Func(Func),
    Extern(Extern),
    Indirect(Value),
}

impl Terminator {
    pub fn successors(&self) -> SmallVec<[Block; 2]> {
        match self {
            Terminator::Br { dest, .. } => [*dest].into_iter().collect(),
            Terminator::CondBr { then_block, else_block, .. } => [*then_block, *else_block].into_iter().collect(),
            Terminator::Switch { cases, default, .. } => cases.iter().map(|(_, b)| *b).chain([*default]).collect(),
            Terminator::Invoke { normal, unwind, .. } => [*normal, *unwind].into_iter().collect(),
            Terminator::BrOnCast { target, fallthrough, .. } => [*target, *fallthrough].into_iter().collect(),
            Terminator::Return { .. } | Terminator::Resume { .. } | Terminator::Unreachable => SmallVec::new(),
        }
    }

    pub fn operands(&self) -> SmallVec<[Value; 4]> {
        let mut out = SmallVec::new();
        self.for_each_operand(&mut |v| out.push(v));
        out
    }

    /// Call `f` for every operand without allocating.
    pub fn for_each_operand(&self, f: &mut impl FnMut(Value)) {
        match self {
            Terminator::Br { args, .. } => {
                for &a in args.iter() {
                    f(a);
                }
            }
            Terminator::CondBr { cond, then_args, else_args, .. } => {
                f(*cond);
                for &a in then_args.iter() {
                    f(a);
                }
                for &a in else_args.iter() {
                    f(a);
                }
            }
            Terminator::Switch { scrutinee, .. } => f(*scrutinee),
            Terminator::Invoke { callee, args, normal_args, .. } => {
                if let InvokeCallee::Indirect(v) = callee {
                    f(*v);
                }
                for &a in args.iter() {
                    f(a);
                }
                for &a in normal_args.iter() {
                    f(a);
                }
            }
            Terminator::BrOnCast { val, target_args, fallthrough_args, .. } => {
                f(*val);
                for &a in target_args.iter() {
                    f(a);
                }
                for &a in fallthrough_args.iter() {
                    f(a);
                }
            }
            Terminator::Resume { exn, sel } => {
                f(*exn);
                f(*sel);
            }
            Terminator::Return { val } => {
                if let Some(v) = val {
                    f(*v);
                }
            }
            Terminator::Unreachable => {}
        }
    }
}

#[derive(Debug, Clone)]
pub struct InstData {
    pub block: Block,
    pub kind: InstKind,
    pub result: Option<Value>,
    /// Source position the instruction was lowered from, when known.
    /// Passes that clone instructions carry it along for free; passes
    /// that drop instructions drop their locations with them.
    pub loc: Option<Location>,
}

/// One `catch`/`cleanup` clause of a landing pad, in source order. The
/// clause list defines the function's type table order (LLVM: the
/// `landingpad` clause list is the type table; `eh.typeid` indexes it).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LpadClause {
    /// `catch @_ZTIx`: the typeinfo global (a `.dataextern` supplied by
    /// libstdc++/the runtime at link time).
    Catch(Global),
    /// `catchall`: `catch(...)`, matches any C++ exception.
    CatchAll,
    /// `cleanup`: destructor chain, rethrows after running.
    Cleanup,
}

#[derive(Debug, Clone, Default)]
pub struct BlockData {
    pub params: Vec<Value>,
    pub insts: Vec<Inst>,
    pub term: Option<Terminator>,
    /// Landing-pad clauses: `Some` exactly on `.lpad` blocks, which carry
    /// the unwinder's two payload params and may only be targeted by an
    /// `unwind` edge.
    pub lpad: Option<SmallVec<[LpadClause; 4]>>,
    /// Set on the scalar-remainder clone header a loop-vectorization
    /// rewrite leaves behind: that loop's trip is the sub-vector-step
    /// remainder by construction, so vectorizing it again would only
    /// nest another vector loop plus remainder, layer on layer across
    /// pipeline reruns. `LoopVec::analyze` refuses marked headers.
    pub loopvec_remainder: bool,
}

/// One function with its own value/inst/block arenas.
/// `local` is internal linkage (`static`): emitted `Local` so
/// definitions never collide across translation units.
/// `weak` is a weak definition (`__attribute__((weak))`, C++ vague
/// linkage from `extern inline`): emitted `Preemptible` so a strong
/// definition in another TU wins and duplicates never error.
/// `inline` is the C `inline` hint from the frontend: the `inline`
/// pass uses a larger budget for marked callees and may inline
/// multi-block bodies that heuristic inlining refuses.
#[derive(Debug, Clone)]
pub struct Function {
    pub name: String,
    pub sig: Signature,
    pub local: bool,
    pub weak: bool,
    pub inline: bool,
    /// MSVC `__forceinline`: the inline pass inlines this function at
    /// its call sites regardless of the size budget (recursion and the
    /// other structural refusals still apply).
    pub force_inline: bool,
    /// `__attribute__((noinline))`: the inline pass never inlines this
    /// function at its call sites.
    pub noinline: bool,
    /// `__attribute__((no_instrument_function))`: excluded from
    /// `-finstrument-functions` entry/exit hooks.
    pub no_instrument_function: bool,
    /// `__attribute__((section("name")))`: emit this function into
    /// that section instead of `.text` (the kernel's `.init.text`).
    /// Backends without per-function sections (Cranelift) reject it.
    pub section: Option<String>,
    /// `__attribute__((alias("target")))`: this function's symbol
    /// denotes the target function's body in this module. The body
    /// below is a plain forwarder for backends without symbol
    /// aliases; the native backend instead binds the symbol to the
    /// target definition itself, so an alias of a weak definition
    /// keeps this TU's instance even when a strong definition of
    /// the target wins the link.
    pub alias_of: Option<Func>,
    /// `__attribute__((naked))`: the body is a single basic-asm block and
    /// the backend emits no prologue, epilogue, or implicit return. Only
    /// backends that encode the asm in place (the native backend) lower
    /// these; the others keep the per-TU assembler-text path.
    pub naked: bool,
    /// Contains a call site that may return twice (`setjmp`): `longjmp`
    /// re-enters the function there with the registers of the first
    /// return, so slot promotion must leave locals in memory.
    pub returns_twice: bool,
    /// The definition carries `__attribute__((async))` (glcc
    /// extension): its body is a stackless coroutine producing a
    /// result of this type (`Void` for `_Future(void)`). The public
    /// symbol starts the coroutine (allocating the boxed frame,
    /// returning the `_Future(T)` handle); a synthesized
    /// `<name>$resume` holds the body. `LowerCoroutines` consumes the
    /// flag (and every `Await`) and clears it — the emitted functions
    /// are plain.
    pub coroutine: Option<Ty>,
    /// The EH personality (`@__gxx_personality_v0`), referenced from the
    /// CIE augmentation when the function has landing pads. `None` for C
    /// functions and `-fno-exceptions` code; the C frontend never emits
    /// EH ops.
    pub personality: Option<Extern>,
    /// Debug record: declaration, parameters, variables, and lexical
    /// blocks. `Some` whenever the function was lowered from source
    /// with debug collection enabled.
    pub debug: Option<FunctionDebug>,
    pub values: IndexVec<Value, ValueData>,
    pub insts: IndexVec<Inst, InstData>,
    pub blocks: IndexVec<Block, BlockData>,
    pub entry: Block,
    /// Debug-only: provenance of constants a pass materialized, keyed by
    /// the fresh value. Empty outside debug-oriented dumps.
    pub origins: std::collections::HashMap<Value, ValueOrigin>,
    /// Memory behavior of each module extern, indexed by [`Extern`].
    /// [`PassManager`](crate::pass::PassManager) fills this before
    /// function passes; a missing entry means [`ExternEffect::clobber`].
    pub(crate) extern_effects: Vec<ExternEffect>,
}

impl Function {
    pub fn new(name: &str, sig: Signature) -> (Self, Block) {
        let mut func = Function {
            name: name.to_string(),
            sig,
            local: false,
            weak: false,
            inline: false,
            force_inline: false,
            noinline: false,
            no_instrument_function: false,
            section: None,
            alias_of: None,
            naked: false,
            returns_twice: false,
            coroutine: None,
            personality: None,
            debug: None,
            values: IndexVec::new(),
            insts: IndexVec::new(),
            blocks: IndexVec::new(),
            entry: Block::from_usize(0),
            origins: std::collections::HashMap::new(),
            extern_effects: Vec::new(),
        };
        let entry = func.push_block(vec![]);
        func.entry = entry;
        (func, entry)
    }

    pub(crate) fn set_extern_effects(&mut self, effects: &[ExternEffect]) {
        self.extern_effects.clear();
        self.extern_effects.extend_from_slice(effects);
    }

    pub(crate) fn extern_effect(&self, target: Extern) -> ExternEffect {
        self.extern_effects.get(target.index()).copied().unwrap_or_default()
    }

    pub fn push_block(&mut self, param_tys: Vec<Ty>) -> Block {
        let block = self.blocks.push(BlockData::default());
        for (i, ty) in param_tys.into_iter().enumerate() {
            let v = self.values.push(ValueData {
                ty,
                def: Def::Param(block, i as u32),
            });
            self.blocks[block].params.push(v);
        }
        block
    }

    pub fn push_const(&mut self, c: Const) -> Value {
        let c = c.canonical();
        let ty = c.ty();
        self.values.push(ValueData { ty, def: Def::Const(c) })
    }

    pub fn const_value(&self, v: Value) -> Option<&Const> {
        match &self.values[v].def {
            Def::Const(c) => Some(c),
            _ => None,
        }
    }

    pub fn use_count(&self, v: Value) -> usize {
        let mut n = 0;
        for inst in self.insts.iter() {
            inst.kind.for_each_operand(&mut |o| {
                if o == v {
                    n += 1;
                }
            });
        }
        for block in self.blocks.iter() {
            if let Some(term) = &block.term {
                term.for_each_operand(&mut |o| {
                    if o == v {
                        n += 1;
                    }
                });
            }
        }
        n
    }

    /// Count every use once, for passes that query many values.
    pub fn count_all_uses(&self) -> std::collections::HashMap<Value, usize> {
        let mut counts = std::collections::HashMap::new();
        for inst in self.insts.iter() {
            inst.kind.for_each_operand(&mut |o| {
                *counts.entry(o).or_insert(0) += 1;
            });
        }
        for block in self.blocks.iter() {
            if let Some(term) = &block.term {
                term.for_each_operand(&mut |o| {
                    *counts.entry(o).or_insert(0) += 1;
                });
            }
        }
        counts
    }

    /// Count uses from instructions and terminators still present in
    /// blocks, indexed by value. Arena-orphaned instructions (unlinked
    /// by an earlier pass) do not count: they cannot execute, and
    /// letting them keep their operands alive would defeat dead-code
    /// elimination after any pass that removes instructions from blocks.
    pub fn count_resident_uses(&self) -> Vec<u32> {
        let mut counts = vec![0u32; self.values.len()];
        for block in self.blocks.iter() {
            for inst in &block.insts {
                self.insts[*inst].kind.for_each_operand(&mut |o| counts[o.index()] += 1);
            }
            if let Some(term) = &block.term {
                term.for_each_operand(&mut |o| counts[o.index()] += 1);
            }
        }
        counts
    }

    /// Which arena entries are still listed in a block, indexed by
    /// instruction. Cheaper than a `HashSet<Inst>` for membership tests.
    pub fn resident_mask(&self) -> Vec<bool> {
        let mut mask = vec![false; self.insts.len()];
        for block in self.blocks.iter() {
            for &inst in &block.insts {
                mask[inst.index()] = true;
            }
        }
        mask
    }

    /// Replace every operand occurrence of `old` with `new`.
    ///
    /// Every arena entry is visited because some passes temporarily
    /// detach a block's instruction list while rewriting it; rebuilding
    /// an `InstKind` is avoided unless `old` is actually an operand.
    pub fn replace_uses(&mut self, old: Value, new: Value) {
        if old == new {
            return;
        }
        for inst in self.insts.iter_mut() {
            let mut uses_old = false;
            inst.kind.for_each_operand(&mut |v| {
                if v == old {
                    uses_old = true;
                }
            });
            if uses_old {
                inst.kind = remap_inst(&inst.kind, |v| if v == old { new } else { v });
            }
        }
        for block in self.blocks.iter_mut() {
            if let Some(term) = block.term.take() {
                block.term = Some(remap_term(&term, |v| if v == old { new } else { v }));
            }
        }
    }

    /// Rewrite every operand through `map` in one sweep over the live
    /// blocks and their terminators; values absent from the map stay
    /// unchanged. The map is applied once, so chains (`a -> b`,
    /// `b -> c`) must be collapsed by the caller.
    ///
    /// Callers hold all block lists attached; orphaned arena entries
    /// cannot be used and are left alone, which keeps the sweep
    /// proportional to live code.
    pub fn remap_operands(&mut self, map: &std::collections::HashMap<Value, Value>) {
        if map.is_empty() {
            return;
        }
        let remap = |v: Value| map.get(&v).copied().unwrap_or(v);
        let insts = &mut self.insts;
        for block in self.blocks.iter_mut() {
            for &id in &block.insts {
                let inst = &mut insts[id];
                let mut hit = false;
                inst.kind.for_each_operand(&mut |v| hit |= map.contains_key(&v));
                if hit {
                    inst.kind = remap_inst(&inst.kind, remap);
                }
            }
            if let Some(term) = block.term.take() {
                let mut hit = false;
                term.for_each_operand(&mut |v| hit |= map.contains_key(&v));
                block.term = Some(if hit { remap_term(&term, remap) } else { term });
            }
        }
    }

    /// Reachable blocks from the entry following terminator edges.
    pub fn reachable_blocks(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![self.entry];
        seen[self.entry.index()] = true;
        while let Some(b) = stack.pop() {
            if let Some(term) = &self.blocks[b].term {
                for s in term.successors() {
                    if s.index() < seen.len() && !seen[s.index()] {
                        seen[s.index()] = true;
                        stack.push(s);
                    }
                }
            }
        }
        seen
    }
}

pub(crate) fn remap_inst(kind: &InstKind, swap: impl Fn(Value) -> Value) -> InstKind {
    match kind {
        InstKind::Add(a, b) => InstKind::Add(swap(*a), swap(*b)),
        InstKind::Sub(a, b) => InstKind::Sub(swap(*a), swap(*b)),
        InstKind::Mul(a, b) => InstKind::Mul(swap(*a), swap(*b)),
        InstKind::Umulh(a, b) => InstKind::Umulh(swap(*a), swap(*b)),
        InstKind::Smulh(a, b) => InstKind::Smulh(swap(*a), swap(*b)),
        InstKind::Udiv(a, b) => InstKind::Udiv(swap(*a), swap(*b)),
        InstKind::Sdiv(a, b) => InstKind::Sdiv(swap(*a), swap(*b)),
        InstKind::Urem(a, b) => InstKind::Urem(swap(*a), swap(*b)),
        InstKind::Srem(a, b) => InstKind::Srem(swap(*a), swap(*b)),
        InstKind::And(a, b) => InstKind::And(swap(*a), swap(*b)),
        InstKind::Or(a, b) => InstKind::Or(swap(*a), swap(*b)),
        InstKind::Xor(a, b) => InstKind::Xor(swap(*a), swap(*b)),
        InstKind::Shl(a, b) => InstKind::Shl(swap(*a), swap(*b)),
        InstKind::LShr(a, b) => InstKind::LShr(swap(*a), swap(*b)),
        InstKind::AShr(a, b) => InstKind::AShr(swap(*a), swap(*b)),
        InstKind::Neg(a) => InstKind::Neg(swap(*a)),
        InstKind::Not(a) => InstKind::Not(swap(*a)),
        InstKind::FAdd(a, b) => InstKind::FAdd(swap(*a), swap(*b)),
        InstKind::FSub(a, b) => InstKind::FSub(swap(*a), swap(*b)),
        InstKind::FMul(a, b) => InstKind::FMul(swap(*a), swap(*b)),
        InstKind::FDiv(a, b) => InstKind::FDiv(swap(*a), swap(*b)),
        InstKind::FNeg(a) => InstKind::FNeg(swap(*a)),
        InstKind::Ceil(a) => InstKind::Ceil(swap(*a)),
        InstKind::Floor(a) => InstKind::Floor(swap(*a)),
        InstKind::Sqrt(a) => InstKind::Sqrt(swap(*a)),
        InstKind::Clz(a) => InstKind::Clz(swap(*a)),
        InstKind::Ctz(a) => InstKind::Ctz(swap(*a)),
        InstKind::Popcnt(a) => InstKind::Popcnt(swap(*a)),
        InstKind::Bswap(a) => InstKind::Bswap(swap(*a)),
        InstKind::Splat(a) => InstKind::Splat(swap(*a)),
        InstKind::ExtractLane { vec, lane } => InstKind::ExtractLane { vec: swap(*vec), lane: *lane },
        InstKind::ShuffleVector { lhs, rhs, lanes } => InstKind::ShuffleVector {
            lhs: swap(*lhs),
            rhs: swap(*rhs),
            lanes: lanes.clone(),
        },
        InstKind::Sssea { op, lhs, rhs, imm } => InstKind::Sssea {
            op: *op,
            lhs: swap(*lhs),
            rhs: rhs.map(swap),
            imm: *imm,
        },
        InstKind::PackedInt { op, lhs, rhs, imm } => InstKind::PackedInt {
            op: *op,
            lhs: swap(*lhs),
            rhs: rhs.map(swap),
            imm: *imm,
        },
        InstKind::Sse41 { op, lhs, rhs, aux, imm } => InstKind::Sse41 {
            op: *op,
            lhs: swap(*lhs),
            rhs: rhs.map(|v| swap(v)),
            aux: aux.map(swap),
            imm: *imm,
        },
        InstKind::SampleImage { image, coord } => InstKind::SampleImage {
            image: swap(*image),
            coord: swap(*coord),
        },
        InstKind::Min { a, b } => InstKind::Min { a: swap(*a), b: swap(*b) },
        InstKind::Max { a, b } => InstKind::Max { a: swap(*a), b: swap(*b) },
        InstKind::Icmp { pred, lhs, rhs } => InstKind::Icmp {
            pred: *pred,
            lhs: swap(*lhs),
            rhs: swap(*rhs),
        },
        InstKind::Fcmp { pred, lhs, rhs } => InstKind::Fcmp {
            pred: *pred,
            lhs: swap(*lhs),
            rhs: swap(*rhs),
        },
        InstKind::Trunc(a) => InstKind::Trunc(swap(*a)),
        InstKind::Zext(a) => InstKind::Zext(swap(*a)),
        InstKind::Sext(a) => InstKind::Sext(swap(*a)),
        InstKind::Bitcast(a) => InstKind::Bitcast(swap(*a)),
        InstKind::SItoF(a) => InstKind::SItoF(swap(*a)),
        InstKind::UItoF(a) => InstKind::UItoF(swap(*a)),
        InstKind::SFtoI(a) => InstKind::SFtoI(swap(*a)),
        InstKind::UFtoI(a) => InstKind::UFtoI(swap(*a)),
        InstKind::Fptrunc(a) => InstKind::Fptrunc(swap(*a)),
        InstKind::Fpext(a) => InstKind::Fpext(swap(*a)),
        InstKind::PtrToInt(a) => InstKind::PtrToInt(swap(*a)),
        InstKind::IntToPtr(a) => InstKind::IntToPtr(swap(*a)),
        InstKind::Select { cond, then_val, else_val } => InstKind::Select {
            cond: swap(*cond),
            then_val: swap(*then_val),
            else_val: swap(*else_val),
        },
        InstKind::Alloca { pointee, count } => InstKind::Alloca {
            pointee: pointee.clone(),
            count: *count,
        },
        InstKind::DynamicAlloca { size } => InstKind::DynamicAlloca { size: swap(*size) },
        InstKind::Load { addr, flags } => InstKind::Load { addr: swap(*addr), flags: *flags },
        InstKind::Store { addr, val, flags } => InstKind::Store {
            addr: swap(*addr),
            val: swap(*val),
            flags: *flags,
        },
        InstKind::GetElementPtr { base, indices } => {
            let mut next = SmallVec::new();
            for idx in indices.iter() {
                match idx {
                    GepIndex::Index(v) => next.push(GepIndex::Index(swap(*v))),
                    other => next.push(other.clone()),
                }
            }
            InstKind::GetElementPtr { base: swap(*base), indices: next }
        }
        InstKind::ExtractValue { agg, index } => InstKind::ExtractValue { agg: swap(*agg), index: *index },
        InstKind::InsertValue { agg, elem, index } => InstKind::InsertValue {
            agg: swap(*agg),
            elem: swap(*elem),
            index: *index,
        },
        InstKind::Memcpy { dst, src, len } => InstKind::Memcpy {
            dst: swap(*dst),
            src: swap(*src),
            len: *len,
        },
        InstKind::GlobalAddr { global } => InstKind::GlobalAddr { global: *global },
        InstKind::Memset { dst, byte, len } => InstKind::Memset {
            dst: swap(*dst),
            byte: *byte,
            len: *len,
        },
        InstKind::FuncAddr { func } => InstKind::FuncAddr { func: *func },
        InstKind::ExternAddr { target } => InstKind::ExternAddr { target: *target },
        InstKind::VaStart { ap } => InstKind::VaStart { ap: swap(*ap) },
        InstKind::VaArg { ap } => InstKind::VaArg { ap: swap(*ap) },
        InstKind::VaEnd { ap } => InstKind::VaEnd { ap: swap(*ap) },
        InstKind::VaCopy { dst, src } => InstKind::VaCopy { dst: swap(*dst), src: swap(*src) },
        InstKind::Call { callee, args } => InstKind::Call {
            callee: *callee,
            args: args.iter().map(|&a| swap(a)).collect(),
        },
        InstKind::CallIndirect { callee, args, sig } => InstKind::CallIndirect {
            callee: swap(*callee),
            args: args.iter().map(|&a| swap(a)).collect(),
            sig: sig.clone(),
        },
        InstKind::CallExtern { target, args } => InstKind::CallExtern {
            target: *target,
            args: args.iter().map(|&a| swap(a)).collect(),
        },
        InstKind::Await { fut } => InstKind::Await { fut: swap(*fut) },
        InstKind::AtomicLoad { addr } => InstKind::AtomicLoad { addr: swap(*addr) },
        InstKind::WasmGcStructNew { ty, args } => InstKind::WasmGcStructNew {
            ty: ty.clone(),
            args: args.iter().map(|&a| swap(a)).collect(),
        },
        InstKind::WasmGcStructNewDefault { ty } => InstKind::WasmGcStructNewDefault { ty: ty.clone() },
        InstKind::WasmGcStructGet { obj, field } => InstKind::WasmGcStructGet { obj: swap(*obj), field: *field },
        InstKind::WasmGcStructGetS { obj, field } => InstKind::WasmGcStructGetS { obj: swap(*obj), field: *field },
        InstKind::WasmGcStructGetU { obj, field } => InstKind::WasmGcStructGetU { obj: swap(*obj), field: *field },
        InstKind::WasmGcStructSet { obj, field, val } => InstKind::WasmGcStructSet {
            obj: swap(*obj),
            field: *field,
            val: swap(*val),
        },
        InstKind::WasmGcArrayNew { id, elem, init, len } => InstKind::WasmGcArrayNew {
            id: *id,
            elem: elem.clone(),
            init: swap(*init),
            len: swap(*len),
        },
        InstKind::WasmGcArrayNewDefault { id, elem, len } => InstKind::WasmGcArrayNewDefault {
            id: *id,
            elem: elem.clone(),
            len: swap(*len),
        },
        InstKind::WasmGcArrayNewFixed { id, elem, args } => InstKind::WasmGcArrayNewFixed {
            id: *id,
            elem: elem.clone(),
            args: args.iter().map(|&a| swap(a)).collect(),
        },
        InstKind::WasmGcArrayLen { arr } => InstKind::WasmGcArrayLen { arr: swap(*arr) },
        InstKind::WasmGcArrayGet { arr, idx } => InstKind::WasmGcArrayGet { arr: swap(*arr), idx: swap(*idx) },
        InstKind::WasmGcArrayGetS { arr, idx } => InstKind::WasmGcArrayGetS { arr: swap(*arr), idx: swap(*idx) },
        InstKind::WasmGcArrayGetU { arr, idx } => InstKind::WasmGcArrayGetU { arr: swap(*arr), idx: swap(*idx) },
        InstKind::WasmGcArraySet { arr, idx, val } => InstKind::WasmGcArraySet {
            arr: swap(*arr),
            idx: swap(*idx),
            val: swap(*val),
        },
        InstKind::WasmGcRefNull { heap } => InstKind::WasmGcRefNull { heap: heap.clone() },
        InstKind::WasmGcRefIsNull { val } => InstKind::WasmGcRefIsNull { val: swap(*val) },
        InstKind::WasmGcRefTest { val, heap, nullable } => InstKind::WasmGcRefTest {
            val: swap(*val),
            heap: heap.clone(),
            nullable: *nullable,
        },
        InstKind::WasmGcRefCast { val, heap, nullable } => InstKind::WasmGcRefCast {
            val: swap(*val),
            heap: heap.clone(),
            nullable: *nullable,
        },
        InstKind::WasmGcArrayFill { arr, off, val, len } => InstKind::WasmGcArrayFill {
            arr: swap(*arr),
            off: swap(*off),
            val: swap(*val),
            len: swap(*len),
        },
        InstKind::WasmGcArrayCopy { dst, dst_off, src, src_off, len } => InstKind::WasmGcArrayCopy {
            dst: swap(*dst),
            dst_off: swap(*dst_off),
            src: swap(*src),
            src_off: swap(*src_off),
            len: swap(*len),
        },
        InstKind::WasmGcRefFunc { func } => InstKind::WasmGcRefFunc { func: *func },
        InstKind::WasmGcRefI31 { val } => InstKind::WasmGcRefI31 { val: swap(*val) },
        InstKind::WasmGcI31GetS { val } => InstKind::WasmGcI31GetS { val: swap(*val) },
        InstKind::WasmGcI31GetU { val } => InstKind::WasmGcI31GetU { val: swap(*val) },
        InstKind::WasmGcAnyConvertExtern { val } => InstKind::WasmGcAnyConvertExtern { val: swap(*val) },
        InstKind::WasmGcExternConvertAny { val } => InstKind::WasmGcExternConvertAny { val: swap(*val) },
        InstKind::WasmGcArrayInitData { arr, off, src_off, len, data } => InstKind::WasmGcArrayInitData {
            arr: swap(*arr),
            off: swap(*off),
            src_off: swap(*src_off),
            len: swap(*len),
            data: data.clone(),
        },
        InstKind::WasmGcArrayInitElem { arr, off, src_off, len, elems } => InstKind::WasmGcArrayInitElem {
            arr: swap(*arr),
            off: swap(*off),
            src_off: swap(*src_off),
            len: swap(*len),
            elems: elems.clone(),
        },
        InstKind::InlineAsm { block } => {
            let mut next = block.clone();
            for operand in &mut next.operands {
                operand.value = swap(operand.value);
            }
            InstKind::InlineAsm { block: next }
        }
        InstKind::AtomicStore { addr, val } => InstKind::AtomicStore {
            addr: swap(*addr),
            val: swap(*val),
        },
        InstKind::AtomicRmw { op, addr, val } => InstKind::AtomicRmw {
            op: *op,
            addr: swap(*addr),
            val: swap(*val),
        },
        InstKind::AtomicCas { addr, expected, replacement } => InstKind::AtomicCas {
            addr: swap(*addr),
            expected: swap(*expected),
            replacement: swap(*replacement),
        },
        InstKind::AtomicFence => InstKind::AtomicFence,
        InstKind::GetFramePointer => InstKind::GetFramePointer,
        InstKind::ReadRegister { reg } => InstKind::ReadRegister { reg: reg.clone() },
        InstKind::WriteRegister { reg, val } => InstKind::WriteRegister {
            reg: reg.clone(),
            val: swap(*val),
        },
        InstKind::EhTypeId { typeinfo } => InstKind::EhTypeId { typeinfo: *typeinfo },
    }
}

pub(crate) fn remap_term(term: &Terminator, swap: impl Fn(Value) -> Value) -> Terminator {
    match term {
        Terminator::Br { dest, args } => Terminator::Br {
            dest: *dest,
            args: args.iter().map(|&a| swap(a)).collect(),
        },
        Terminator::CondBr {
            cond,
            then_block,
            else_block,
            then_args,
            else_args,
        } => Terminator::CondBr {
            cond: swap(*cond),
            then_block: *then_block,
            else_block: *else_block,
            then_args: then_args.iter().map(|&a| swap(a)).collect(),
            else_args: else_args.iter().map(|&a| swap(a)).collect(),
        },
        Terminator::BrOnCast { val, heap, nullable, on_success, target, target_args, fallthrough, fallthrough_args } => Terminator::BrOnCast {
            val: swap(*val),
            heap: heap.clone(),
            nullable: *nullable,
            on_success: *on_success,
            target: *target,
            target_args: target_args.iter().map(|&a| swap(a)).collect(),
            fallthrough: *fallthrough,
            fallthrough_args: fallthrough_args.iter().map(|&a| swap(a)).collect(),
        },
        Terminator::Switch { scrutinee, cases, default } => Terminator::Switch {
            scrutinee: swap(*scrutinee),
            cases: cases.clone(),
            default: *default,
        },
        Terminator::Return { val } => Terminator::Return { val: val.map(swap) },
        Terminator::Invoke {
            callee,
            args,
            sig,
            normal,
            normal_args,
            unwind,
        } => Terminator::Invoke {
            callee: match callee {
                InvokeCallee::Func(f) => InvokeCallee::Func(*f),
                InvokeCallee::Extern(e) => InvokeCallee::Extern(*e),
                InvokeCallee::Indirect(v) => InvokeCallee::Indirect(swap(*v)),
            },
            args: args.iter().map(|&a| swap(a)).collect(),
            sig: sig.clone(),
            normal: *normal,
            normal_args: normal_args.iter().map(|&a| swap(a)).collect(),
            unwind: *unwind,
        },
        Terminator::Resume { exn, sel } => Terminator::Resume { exn: swap(*exn), sel: swap(*sel) },
        Terminator::Unreachable => Terminator::Unreachable,
    }
}

/// A relocation inside a global byte image: the address of module
/// storage patched at link time over the zeroed image.
#[derive(Debug, Clone)]
pub enum DataReloc {
    /// Address of a module global (defined or imported) plus a byte
    /// addend (`&arr[i]`, `&s.member`, `&x + k`).
    Global { target: Global, addend: i64 },
    /// Address of a defined module function.
    Func { target: Func },
    /// Address of an imported function.
    FuncExtern { target: Extern },
    /// Symbol not (yet) known at parse time — a forward reference to
    /// a global defined later in the file. parse_module resolves
    /// these once every line has been parsed; the variant never
    /// survives into a returned module.
    Deferred { name: String, addend: i64, line: u32 },
}

/// Module-level global with an optional constant initializer.
/// `external` names storage defined elsewhere (a pure `extern`
/// declaration): declared as an import with no image, the data twin
/// of a prototype-only `Extern` function. `local` is internal
/// linkage (`static`, block-statics, and anonymous objects): emitted
/// `Local` so definitions never collide across translation units.
/// `weak` is a weak definition (ELF `STB_WEAK`), emitted
/// `Preemptible` like a weak function. `tls` is thread-local storage
/// (`_Thread_local`/`__thread`): declared as a TLS symbol and
/// addressed through `tls_value`, never `symbol_value`. `align` is
/// the object's required alignment (`type_align`), the `set_align`
/// every definition needs. `section` overrides the default section
/// for linker-collected data (`.init_array`/`.fini_array`).
/// `writable` is false for objects the program must never modify
/// (string literals): the backend places them in read-only storage.
#[derive(Debug, Clone)]
pub struct GlobalData {
    pub name: String,
    pub ty: Ty,
    pub init: Option<Const>,
    pub external: bool,
    pub local: bool,
    /// Hidden visibility: non-preemptible even when `external`
    /// (direct PC-relative addressing, no GOT entry).
    pub hidden: bool,
    pub weak: bool,
    pub tls: bool,
    pub writable: bool,
    pub align: Option<u64>,
    pub section: Option<String>,
    /// Link-time patches over the image (`Const::Bytes` only), at
    /// ordinary pointer width.
    pub relocs: Vec<(u64, DataReloc)>,
    /// Link-time patches that write only 32 bits: a `__ptr32` pointer
    /// field whose initializer is an address. Kept apart from
    /// `relocs` because the backend's default data relocation is
    /// pointer-width and cannot express a 4-byte patch.
    pub relocs32: Vec<(u64, DataReloc)>,
    /// Debug record for module-level objects; `None` for synthesized
    /// storage (string literals, compound literals, import shims).
    pub debug: Option<GlobalDebug>,
}

/// How a call to an external function may touch program-visible memory.
///
/// The default is deliberately the most conservative answer: an import
/// may read and write any memory the program can name. Frontends that
/// know more about a runtime helper can opt it into narrower behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExternEffect {
    /// May read program-visible memory.
    pub reads: bool,
    /// May write program-visible memory.
    pub writes: bool,
    /// A pointer result is a fresh allocation that cannot alias any
    /// object that was live at the call.
    pub allocates: bool,
}

impl ExternEffect {
    /// An ordinary external call: it may read or write anything.
    pub const fn clobber() -> Self {
        Self {
            reads: true,
            writes: true,
            allocates: false,
        }
    }

    /// The call has no effect on program-visible memory. It may still
    /// have other side effects, so it is not necessarily removable.
    pub const fn neutral() -> Self {
        Self {
            reads: false,
            writes: false,
            allocates: false,
        }
    }

    /// The call may read program-visible memory but never writes it.
    pub const fn read_only() -> Self {
        Self {
            reads: true,
            writes: false,
            allocates: false,
        }
    }

    /// The call is an allocator: it may inspect existing memory (for
    /// example, a collector tracing roots) but it does not modify it.
    /// A pointer result is fresh and does not alias an existing object.
    pub const fn allocator() -> Self {
        Self {
            reads: true,
            writes: false,
            allocates: true,
        }
    }
}

impl Default for ExternEffect {
    fn default() -> Self {
        Self::clobber()
    }
}

/// A function defined outside this module: name plus signature for
/// import. Variadic imports take the platform foreign-variadic path.
#[derive(Debug, Clone)]
pub struct ExternData {
    pub name: String,
    pub sig: crate::ty::Signature,
    /// Weak declaration with no definition in this module: the object
    /// marks the undefined symbol `STB_WEAK`, so the linker resolves it
    /// to zero instead of reporting it (GCC's `extern ... __attribute__((weak))`).
    pub weak: bool,
    /// Hidden visibility: non-preemptible (see `GlobalData::hidden`).
    pub hidden: bool,
    /// Memory behavior an optimizer may assume at call sites.
    pub effect: ExternEffect,
}

/// Whole compilation unit: functions plus globals plus externs.
#[derive(Debug, Clone, Default)]
pub struct Module {
    pub funcs: IndexVec<Func, Function>,
    pub globals: IndexVec<Global, GlobalData>,
    pub externs: IndexVec<Extern, ExternData>,
    /// Constructors to run before `main`: the object layer emits each
    /// target's address into `.init_array`, in this order (link order
    /// of the per-TU sections then decides the final run order).
    pub init_funcs: Vec<Func>,
    /// Source file table; [`Location::file`] indexes it.
    pub files: Vec<File>,
    /// Shared debug type table; [`crate::debug::DebugTypeId`] indexes it.
    pub debug_types: Vec<DebugType>,
    /// Names mentioned by file-scope assembler text. Those references
    /// are invisible to MIR liveness (the kernel's initcall tables are
    /// emitted as asm), so keep matching functions and globals.
    pub asm_roots: std::collections::HashSet<String>,
}

impl Module {
    pub fn new() -> Self {
        Module::default()
    }

    pub fn push_func(&mut self, func: Function) -> Func {
        self.funcs.push(func)
    }

    pub fn push_global(&mut self, name: &str, ty: Ty, init: Option<Const>) -> Global {
        self.globals.push(GlobalData {
            name: name.to_string(),
            ty,
            init,
            external: false,
            local: false,
            hidden: false,
            weak: false,
            tls: false,
            writable: true,
            align: None,
            section: None,
            relocs: Vec::new(),
            relocs32: Vec::new(),
            debug: None,
        })
    }

    /// Declare storage defined elsewhere: no image is ever attached.
    pub fn push_data_extern(&mut self, name: &str, ty: Ty) -> Global {
        self.globals.push(GlobalData {
            name: name.to_string(),
            ty,
            init: None,
            external: true,
            local: false,
            hidden: false,
            weak: false,
            tls: false,
            writable: true,
            align: None,
            section: None,
            relocs: Vec::new(),
            relocs32: Vec::new(),
            debug: None,
        })
    }

    pub fn push_extern(&mut self, name: &str, sig: crate::ty::Signature) -> Extern {
        // Well-known libc allocation/search functions get their
        // standard effects (the assumption GCC/Clang make for these
        // names); everything else may read and write anything.
        let effect = match name {
            "malloc" | "calloc" | "strdup" | "strndup" | "aligned_alloc" | "memalign" | "valloc" | "pvalloc" => {
                ExternEffect::allocator()
            }
            "strlen" | "strcmp" | "strncmp" | "memcmp" | "strchr" | "strrchr" | "strstr" | "memchr" | "strspn"
            | "strcspn" | "strpbrk" => ExternEffect::read_only(),
            _ => ExternEffect::clobber(),
        };
        self.externs.push(ExternData {
            name: name.to_string(),
            sig,
            weak: false,
            hidden: false,
            effect,
        })
    }
}

#[cfg(test)]
mod tests;
