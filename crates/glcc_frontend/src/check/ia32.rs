//! Checking for GCC's x86 `__builtin_ia32_*` builtins. Only the
//! spellings with real lowering exist here; each checks inline into an
//! [`Ia32Op`] node (no declared prototype), like the `__sync` family.
//! The spelling-to-shape table lives in `check::builtins::ia32`; the
//! lowering lives in `glcc_lower_mir`'s `lower/ia32.rs`: pure MIR
//! sequences where possible (`bsrsi` off `clz`, the rotates off
//! shifts), inline asm for the instructions MIR has no opcode for
//! (`rdtsc`/`rdtscp`/`rdpmc`, the SSE4.2 CRC-32C step).

use super::*;

/// Which lane-0 scalar operation an [`Ia32Op::SsBin`] computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsOp {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
}

/// Which bitwise operation an [`Ia32Op::PsBitwise`] computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PsBitOp {
    And,
    AndN,
    Or,
    Xor,
}

/// The SSE compare predicates, in the instruction's own ordering (the
/// immediate form's 0-7) plus the spelled `n*` swaps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpPred {
    Eq,
    Lt,
    Le,
    Gt,
    Ge,
    Neq,
    Nlt,
    Nle,
    Ngt,
    Nge,
    Ord,
    Unord,
}

/// Which packed float shape an int↔float conversion targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CvtfTy {
    Ps,
    Pd,
}

/// Which lane operation a [`Ia32Op::Vec128Bin`] computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vec128BinOp {
    Add,
    Sub,
    And,
    AndN,
    Or,
    Xor,
}

/// The direction of a 128-bit integer lane shift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vec128ShiftDir {
    Ll,
    Lr,
    Ar,
}

/// The saturation range a [`Ia32Op::Vec128Pack`] clamps each lane to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vec128PackKind {
    SignedByte,
    SignedWord,
    UnsignedByte,
    /// `packusdw128`: signed 32-bit lanes to unsigned 16-bit lanes.
    UnsignedWord,
}

/// Which subvector a [`Ia32Op::Vec128Shuf`] permutes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vec128ShufMode {
    D,
    LowW,
    HighW,
}

/// Which flag combination a `ptest` spelling returns: `z` is
/// `ZF` (`lhs & rhs == 0`), `c` is `CF` (`rhs & ~lhs == 0`), and
/// `nzc` is `!ZF && !CF`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PtestKind {
    Z,
    C,
    NzC,
}

/// Which lane shape an SSE4.1 blend spelling selects between.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendKind {
    /// `pblendw128`: 16-bit integer lanes, immediate mask.
    Epi16,
    /// `blendps`: single-precision lanes, immediate mask.
    Ps,
    /// `blendpd`: double-precision lanes, immediate mask.
    Pd,
    /// `pblendvb128`: byte lanes, mask in `xmm0`.
    Epi8,
}

/// Which result a string-compare flag spelling (`...a/c/o/s/z`)
/// extracts from the `pcmpistr`/`pcmpestr` flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcmpFlagSel {
    /// The `...i` spelling: the least/most significant match index.
    Index,
    /// `a`: neither CF nor ZF is set.
    All,
    /// `c`: CF, the result mask is nonzero.
    Carry,
    /// `o`: OF, result bit 0.
    Overflow,
    /// `s`: SF, the first operand is short (contains a null, or its
    /// explicit length is below the element count).
    Sign,
    /// `z`: ZF, the second operand is short the same way.
    Zero,
}

/// The COMISS flag test a [`Ia32Op::Comi`] returns: which of ZF/CF
/// (and their complement) the spelling reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComiPred {
    Eq,
    Lt,
    Le,
    Gt,
    Ge,
    Neq,
}

/// Which x86 builtin an `Ia32` node computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ia32Op {
    /// `int __builtin_ia32_bsrsi(int)`: bit-scan reverse — the index
    /// of the highest set bit. Undefined for a zero operand (lowered
    /// to `-1`).
    Bsr32,
    /// `long long __builtin_ia32_bsrdi(long long)`.
    Bsr64,
    /// `unsigned __builtin_ia32_crc32{qi,hi,si,di}(C crc, V v)`:
    /// one SSE4.2 CRC-32C (polynomial `0x11EDC6F41`) step over a
    /// 1/2/4/8-byte value.
    Crc32 {
        width: u8,
    },
    /// `unsigned char __builtin_ia32_rolqi(unsigned char, int)`:
    /// rotate left, the count masked to the width.
    Rol8,
    /// `unsigned short __builtin_ia32_rolhi(unsigned short, int)`.
    Rol16,
    /// `unsigned char __builtin_ia32_rorqi(unsigned char, int)`.
    Ror8,
    /// `unsigned short __builtin_ia32_rorhi(unsigned short, int)`.
    Ror16,
    /// `unsigned char __builtin_ia32_addcarryx_u{32,64}(unsigned char
    /// cin, T a, T b, T *out)`: the ADX carry chain — `*out = a + b +
    /// cin`, returning the carry out.
    AddCarry {
        width: u8,
    },
    /// `unsigned char __builtin_ia32_sbb_u{32,64}(unsigned char cin,
    /// T a, T b, T *out)`: the borrow chain — `*out = a - b - cin`,
    /// returning the borrow out.
    Sbb {
        width: u8,
    },
    /// `T __builtin_ia32_tzcnt_u{16,32,64}(T)`: count trailing zeros,
    /// defined as the width for zero (the BMI1 `tzcnt` contract,
    /// unlike plain `ctz`).
    Tzcnt {
        width: u8,
    },
    /// `T __builtin_ia32_bextr_u{32,64}(T x, T y)`: extract
    /// `y[15:8]` bits starting at `y[7:0]`, zero-filled above.
    Bextr {
        width: u8,
    },
    /// `T __builtin_ia32_bzhi_{si,di}(T x, T y)`: zero every bit at
    /// or above index `y & 0xff`.
    Bzhi {
        width: u8,
    },
    /// `T __builtin_ia32_pdep_{si,di}(T x, T mask)`: scatter the low
    /// bits of `x` into the positions `mask` sets.
    Pdep {
        width: u8,
    },
    /// `T __builtin_ia32_pext_{si,di}(T x, T mask)`: gather the bits
    /// of `x` at the positions `mask` sets down to the low end.
    Pext {
        width: u8,
    },
    /// `unsigned long long __builtin_ia32_rdtsc(void)`: the 64-bit
    /// time-stamp counter.
    Rdtsc,
    /// `unsigned long long __builtin_ia32_rdtscp(unsigned int *)`:
    /// also stores the TSC aux value through the pointer.
    Rdtscp,
    /// `unsigned long long __builtin_ia32_rdpmc(unsigned)`: a
    /// performance-counter read.
    Rdpmc,
    /// `unsigned long long __builtin_ia32_xgetbv(unsigned)`: an XCR
    /// register read.
    Xgetbv,
    /// `void __builtin_ia32_sfence(void)`: a store fence. Lowered to
    /// MIR's full fence, which is stricter but preserves every store
    /// order sfence guarantees.
    Sfence,
    /// `unsigned {int,long long} __builtin_ia32_readeflags_u{32,64}(void)`.
    ReadFlags {
        width: u8,
    },
    /// `void __builtin_ia32_writeeflags_u{32,64}(unsigned ...)`.
    WriteFlags {
        width: u8,
    },
    /// CET shadow-stack builtins (`cetintrin.h`): SSP reads and
    /// increments, token save/restore, and the WRSS/WRUS opaque
    /// stores. `Wrss` covers `wrss{d,q}` and `wruss{d,q}`.
    RdSsp {
        width: u8,
    },
    IncSsp {
        width: u8,
    },
    RstorSsp,
    Wrss {
        uss: bool,
        width: u8,
    },
    ClrSsbsy,
    /// Cache-line hints over one memory operand: `cldemote`,
    /// `clflushopt`, `clwb`, `clflush`.
    CacheOp {
        mnemonic: &'static str,
    },
    /// `T __builtin_ia32_lzcnt_u{16,32,64}(T)`: leading zeros, the
    /// width for zero (the BMI1 `lzcnt` contract).
    Lzcnt {
        width: u8,
    },
    /// `void __builtin_ia32_clzero(void *)`: cache-line zeroing, the
    /// address in `rax`.
    Clzero,
    /// `void __builtin_ia32_directstoreu_u{32,64}(void *, T)`:
    /// non-temporal direct store (`movdiri`).
    DirectStore {
        width: u8,
    },
    /// `void __builtin_ia32_movdir64b(void *, const void *)`: the
    /// 64-byte direct store.
    Movdir64b,
    /// `void __builtin_ia32_x{save,rstor,saveopt,savec,saves}{,64}(
    /// void *, long long)`: extended processor state save/restore,
    /// the bitmap's low and high halves in `eax`/`edx`.
    XSave {
        mnemonic: &'static str,
    },
    /// `unsigned __builtin_ia32_xbegin(void)`: start an RTM
    /// transaction, the abort status (or `-1`) in `eax`.
    Xbegin,
    /// `unsigned char __builtin_ia32_testui(void)`: the UINTR user
    /// interrupt flag, read through `eax`'s low bit.
    Testui,
    /// `void __builtin_ia32_senduipi(unsigned long long)`: send a
    /// user interrupt to the target's UPID.
    Senduipi,
    /// `unsigned {int,long long} __builtin_ia32_rd{fs,gs}base{32,64}(void)`
    /// and the `wr` forms: the FSGSBASE segment-base accesses.
    FsBase {
        write: bool,
        width: u8,
    },
    /// `unsigned int __builtin_ia32_rdpid(void)`.
    Rdpid,
    /// `int __builtin_ia32_xtest(void)`: whether in an RTM/HTM
    /// transaction.
    Xtest,
    /// `void __builtin_ia32_hreset(unsigned)`: the reset select, an
    /// immediate operand.
    Hreset,
    /// `unsigned long long __builtin_ia32_urdmsr(unsigned long long)`
    /// / `void uwrmsr(msr, value)`: the user-mode MSR accesses, the
    /// value in `edx:eax`.
    URdMsr,
    UWrMsr,
    /// `void __builtin_ia32_ptwrite{32,64}(unsigned ...)`: an Intel
    /// Processor Trace payload write.
    PtWrite {
        width: u8,
    },
    /// The MMX integer-SIMD pairs (`padd*`, `psub*`, the packed
    /// compares/interleaves/packs, ...): `__m64` operands in
    /// `mm0`/`mm1`, staged through general registers. The frontend
    /// sees `__m64` as an 8-byte integer (`vector_size` is not
    /// modeled).
    MmxOp {
        mnemonic: &'static str,
    },
    /// The MMX shifts: `psllw` takes the count in `mm1`, the
    /// `psllwi` spellings an immediate.
    MmxShift {
        mnemonic: &'static str,
        imm: bool,
    },
    /// `__builtin_ia32_vec_init_v{4hi,8qi}`: lane composition, done
    /// in pure MIR over the 8-byte integer the frontend sees.
    VecInit {
        lanes: u8,
    },
    /// `__builtin_ia32_vec_init_v2si(int, int)`: the two 32-bit lanes
    /// of an 8-byte vector.
    VecInitV2Si,
    /// `__builtin_ia32_vec_ext_v2si(T, int)`: one 32-bit lane by
    /// constant index.
    VecExtV2Si,
    /// The no-operand instructions (`pause`, `serialize`, `xend`,
    /// `clui`/`stui`, `wbnoinvd`, the CET land trackers).
    NoOperand {
        mnemonic: &'static str,
    },
    /// `void __builtin_ia32_xsetbv(unsigned, long long)`: write an
    /// XCR register.
    XSetBv,
    /// `void __builtin_ia32_umonitor(void *)`: the wait-package
    /// monitor arm.
    UMonitor,
    /// `unsigned int __builtin_ia32_{umwait,tpause}(unsigned,
    /// unsigned long long)`: wait for a monitor or deadline; returns
    /// the wakeup reason in `eax`.
    UWait {
        tpause: bool,
    },
    /// `int __builtin_ia32_enqcmd{s}(void *, const void *)`: enqueue
    /// a 64-byte store, reporting acceptance.
    EnqCmd {
        ordered: bool,
    },
    /// The SSE scalar-tail arithmetic pairs (`addss`, `subss`,
    /// `mulss`, `divss`, `minss`, `maxss`): lane 0 of `__v4sf`
    /// computes, lanes 1-3 pass through from the first operand. The
    /// lowering is pure MIR over extracted lanes; `min`/`max` are the
    /// select forms (a NaN first operand yields the second operand,
    /// matching `minss`/`maxss`).
    SsBin {
        op: SsOp,
    },
    /// `__builtin_ia32_sqrtps(__v4sf)`: square root of every lane.
    SqrtPs,
    /// `__builtin_ia32_sqrtss(__v4sf)`: square root of lane 0.
    SqrtSs,
    /// `__builtin_ia32_rcpss(__v4sf)` / `rsqrtss`: the approximate
    /// reciprocal / reciprocal square root of lane 0, via inline asm
    /// over a memory operand.
    RcpSs {
        rsqrt: bool,
    },
    /// The packed SSE1 arithmetic and min/max pairs (`addps` ..
    /// `maxps`): every lane computes, shape-generically over `__v4sf`.
    PsBin {
        op: SsOp,
    },
    /// The packed bitwise pairs (`andps`, `andnps`, `orps`, `xorps`):
    /// bitwise over the 128 bits regardless of the float lanes.
    PsBitwise {
        op: PsBitOp,
    },
    /// `__builtin_ia32_rcpps(__v4sf)` / `rsqrtps`: the approximate
    /// reciprocal / reciprocal square root of every lane, via inline
    /// asm over a memory operand.
    RcpPs {
        rsqrt: bool,
    },
    /// The SSE compare family (`cmpeqss` .. `cmpunordps`, plus the
    /// raw `cmpss`/`cmpps` immediate forms): `ps` compares every lane
    /// and the mask is the result; `ss` compares lane 0 and passes the
    /// first operand's lanes 1-3 through.
    Cmp {
        ps: bool,
        pred: CmpPred,
    },
    /// `int __builtin_ia32_(u)comi{eq,lt,le,gt,ge,neq}(__v4sf,
    /// __v4sf)`: the COMISS flag tests on lane 0, returned as 0/1.
    /// `comi` and `ucomi` differ only in QNaN signaling; the result
    /// bits are the same, so one lowering serves both.
    Comi {
        pred: ComiPred,
        unordered: bool,
    },
    /// `__builtin_ia32_movss(__v4sf, __v4sf)`: lane 0 of the second
    /// operand over lane 0 of the first.
    MovSs,
    /// The SSE3 `addsub` pairs: even lanes subtract, odd lanes add.
    AddSub {
        ps: bool,
    },
    /// The SSE3 horizontal pairs (`haddps`/`hsubps`/`haddpd`/
    /// `hsubpd`): each operand's adjacent lane pairs collapse into
    /// the result's own half.
    HBin {
        add: bool,
        ps: bool,
    },
    /// `__builtin_ia32_movshdup/movsldup`: the high or low lane of
    /// each adjacent pair duplicated.
    MovDup {
        high: bool,
    },
    /// `__m128i __builtin_ia32_lddqu(const char *)`: an unaligned
    /// 128-bit load, an ordinary load in our lowering.
    Lddqu,
    /// The MMX word/byte extras SSE1 adds (`pmaxsw`, `pminub`,
    /// `pavgb`, `psadbw`, `pextrw`, `pinsrw`, `pmovmskb`, `pshufw`):
    /// the pairs ride [`Ia32Op::MmxOp`]; the immediate and flag forms
    /// get their own ops.
    Pextrw,
    Pinsrw,
    Pmovmskb,
    Pshufw,
    /// `void __builtin_ia32_ldmxcsr(unsigned)` /
    /// `unsigned stmxcsr(void)`: the SSE control-status word.
    Ldmxcsr,
    Stmxcsr,
    /// `int __builtin_ia32_movmskps(__v4sf)`: the four sign bits.
    MovmskPs,
    /// `__builtin_ia32_shufps(__v4sf, __v4sf, int)`: the two-bit
    /// per-lane selector, `a` for the low half, `b` for the high.
    ShufPs,
    /// The double-precision mirror of the SSE1 set: everything above
    /// with `__v2df` lanes (SSE2's `*sd`/`*pd` spellings).
    SdBin {
        op: SsOp,
    },
    PdBin {
        op: SsOp,
    },
    CmpPd {
        ps: bool,
        pred: CmpPred,
    },
    SqrtPd,
    SqrtSd,
    ShufPd,
    UnpckPd {
        high: bool,
    },
    LoadHalfPd {
        high: bool,
    },
    StoreHalfPd {
        high: bool,
    },
    MovSd,
    CvtSd2Ss,
    CvtSs2Sd,
    CvtSi2Sd {
        width: u8,
    },
    CvtSd2Si {
        width: u8,
        truncate: bool,
    },
    CvtPd2Ps,
    CvtPs2Pd,
    CvtPd2Dq {
        truncate: bool,
    },
    CvtPd2Pi {
        truncate: bool,
    },
    CvtPi2Pd,
    /// The packed int↔float conversions (`cvtdq2ps`, `cvtps2dq`, ...).
    CvtInt2Float {
        to: CvtfTy,
    },
    CvtFloat2Int {
        from: CvtfTy,
        truncate: bool,
    },
    /// `__m128 __builtin_ia32_cvtsi2ss(__v4sf, int)` /
    /// `cvtsi642ss(__v4sf, long long)`: an integer into lane 0, the
    /// first operand's lanes 1-3 through.
    CvtSi2Ss {
        width: u8,
    },
    /// `int/long long __builtin_ia32_(cvt|cvtt)ss2si{,64}(__v4sf)`:
    /// lane 0 to an integer, rounding to nearest (`cvt`) or
    /// truncating (`cvtt`). Rounding goes through the instruction via
    /// inline asm (MIR's float→int is truncating only).
    CvtSs2Si {
        width: u8,
        truncate: bool,
    },
    /// `__m64 __builtin_ia32_(cvt|cvtt)ps2pi(__v4sf)`: lanes 0-1 to
    /// the two 32-bit lanes of an 8-byte vector, rounding (`cvt`) or
    /// truncating (`cvtt`).
    CvtPs2Pi {
        truncate: bool,
    },
    /// `__m128 __builtin_ia32_cvtpi2ps(__v4sf, __v2si)`: the two
    /// integer lanes converted to float into lanes 0-1, the first
    /// operand's lanes 2-3 through.
    CvtPi2Ps,
    /// `__builtin_ia32_movlhps(__v4sf, __v4sf)`: the first operand's
    /// lanes into the low half, the second's into the high half.
    MovLhPs,
    /// `movhlps`: the second operand's high half into the low half,
    /// the first operand's high half stays in the high half.
    MovHlPs,
    /// `unpcklps`/`unpckhps`: the interleave of one operand's low or
    /// high pair with the other's.
    UnpckPs {
        high: bool,
    },
    /// `loadhps`/`loadlps`: the two floats behind the pointer into the
    /// high or low half, the first operand's other half through.
    LoadHalfPs {
        high: bool,
    },
    /// `storehps`/`storelps`: the high or low half to the pointer.
    StoreHalfPs {
        high: bool,
    },
    /// LWP control: `__builtin_ia32_llwpcb(void *)` sets the
    /// asynchronous-event PCB, `slwpcb()` returns it.
    Llwpcb,
    Slwpcb,
    /// MWAIT-family monitor/wait (`monitor`/`monitorx`,
    /// `mwait`/`mwaitx`): address in `eax`, extensions `ecx`, hints
    /// `edx`, with `mwaitx` adding a timer in `ebx`.
    Monitor {
        extended: bool,
    },
    Mwait {
        extended: bool,
    },
    /// `unsigned __builtin_ia32_rdpkru(void)` /
    /// `void wrpkru(unsigned)`: the protection-key register, `ecx`
    /// and `edx` required to be zero.
    Rdpkru,
    Wrpkru,
    /// `int __builtin_ia32_{rdseed,rdrand}_{hi,si,di}_step(T *)`:
    /// store a hardware random value through the pointer, returning
    /// whether the value is valid (the instruction's carry flag).
    RdStep {
        rand: bool,
        width: u8,
    },
    /// The SSE2 128-bit integer lane pairs (`padd*128`-class): every
    /// lane computes over first-class 16-byte vectors.
    Vec128Bin {
        op: Vec128BinOp,
    },
    /// `padds*`/`paddus*`/`psubs*`/`psubus*128`: lane-wise add or sub
    /// saturating at the narrower lane's signed or unsigned range.
    Vec128Sat {
        add: bool,
        unsigned: bool,
    },
    /// `psll*`/`psrl*`/`psra*128` and the `i` immediate forms.
    Vec128Shift {
        dir: Vec128ShiftDir,
        imm: bool,
    },
    /// `pcmpeq*128`/`pcmpgt*128`: lane masks of 0/`-1`.
    Vec128Cmp {
        eq: bool,
    },
    /// `pmax*`/`pmin*128`.
    Vec128MinMax {
        min: bool,
        signed: bool,
    },
    /// `pavgb128`/`pavgw128`: the unsigned rounding average.
    Vec128Avg,
    /// `packsswb128`/`packssdw128`/`packuswb128`: the operands' lanes
    /// saturate and truncate into the narrow result's halves.
    Vec128Pack {
        kind: Vec128PackKind,
    },
    /// `pmulhw128`/`pmulhuw128`: the high half of each lane product.
    Vec128Mul {
        high: bool,
    },
    /// `pmaddwd128`: each pair's two 16-bit products summed into a
    /// 32-bit result lane.
    Vec128Madd,
    /// `pmuludq128`: the even dwords multiplied into 64-bit lanes.
    Vec128MullDq,
    /// `pmuldq128`: the even signed dwords multiplied into 64-bit
    /// lanes.
    Vec128MulDq,
    /// `psadbw128`: sums of absolute byte differences, one per
    /// 8-byte block, in the block's low 16 bits.
    Vec128Sad,
    /// `punpck{h,l}*128`: the lane interleave of the operands'
    /// halves.
    Vec128Unpck {
        high: bool,
    },
    /// `pshufd`/`pshuflw`/`pshufhw`: the two-bit-per-lane selector
    /// over the dwords or the low/high words.
    Vec128Shuf {
        mode: Vec128ShufMode,
    },
    /// `__builtin_ia32_vec_ext_v4si(__v4si, int)`: one dword lane by
    /// constant index.
    VecExtV4Si,
    /// `__builtin_ia32_vec_ext_v16qi(__v16qi, int)`: one byte lane by
    /// constant index.
    VecExtV16Qi,
    /// `__builtin_ia32_vec_ext_v4sf(__v4sf, int)`: one float lane by
    /// constant index.
    VecExtV4Sf,
    /// `__builtin_ia32_vec_ext_v2di(__v2di, int)`: one qword lane by
    /// constant index.
    VecExtV2Di,
    /// `__builtin_ia32_vec_set_v16qi(__v16qi, char, int)`: one byte
    /// lane replaced by constant index.
    VecSetV16Qi,
    /// `__builtin_ia32_vec_set_v4si(__v4si, int, int)`: one dword lane
    /// replaced by constant index.
    VecSetV4Si,
    /// `__builtin_ia32_vec_set_v2di(__v2di, long long, int)`: one
    /// qword lane replaced by constant index.
    VecSetV2Di,
    /// Clang `__builtin_elementwise_sqrt(x)`: the square root of
    /// every lane (or of the scalar).
    Vec128Sqrt,
    /// Clang `__builtin_convertvector(v, T)`: the element-wise
    /// conversion to the target vector type.
    ConvertVector,
    /// Clang `__builtin_nontemporal_store(v, p)`: a non-temporal
    /// store, an ordinary store in our lowering.
    NtStore,
    /// `__builtin_ia32_undef128()`: an undefined 128-bit vector.
    Undef,
    /// `psl{,r}dqi128` (GCC, count in bits) and Clang
    /// `psl{,r}dqi128_byteshift` (count in bytes): the whole
    /// 128-bit register shifted by whole bytes, zero-filled.
    VecByteShift {
        left: bool,
        bits: bool,
    },
    /// The SSSE3 horizontal pairs (`phaddw`/`phaddd`/`phsubw`/
    /// `phsubd` and the saturating `phaddsw`/`phsubsw` spellings, in
    /// 128-bit and MMX forms): each operand's adjacent lane pairs
    /// collapse into the result's own half.
    SsseaHBin {
        add: bool,
        sat: bool,
    },
    /// `pmaddubsw{,128}`: the first operand's unsigned bytes times
    /// the second's signed bytes, adjacent products summed and
    /// saturated to signed 16-bit lanes.
    SsseaMaddUbsw,
    /// `pmulhrsw{,128}`: `(a * b + 1<<14) >> 15` per signed 16-bit
    /// lane, truncated rather than saturated (so the
    /// `(-32768) * (-32768)` case wraps to `-32768`).
    SsseaMulHrsw,
    /// `pshufb{,128}`: byte lanes of the first operand selected by
    /// the second operand's bytes (a set high bit selects zero, the
    /// low bits index within the operand).
    SsseaShufB,
    /// `psign{b,w,d}{,128}`: each lane of the first operand passed,
    /// negated, or zeroed by the sign of the second operand's lane.
    SsseaSign,
    /// `palignr{,128}`: the second operand's bytes followed by the
    /// first's, shifted right by the constant third operand's bit
    /// count, zero-filled past the end.
    SsseaAlignR,
    /// `pabs{b,w,d}{,128}`: the absolute value of each signed lane,
    /// truncated rather than saturated (the most negative lane
    /// stays itself).
    SsseaAbs,
    /// `__builtin_ia32_pmovmskb128(__v16qi)`: the 16 byte sign bits.
    Pmovmskb128,
    /// `__builtin_ia32_movq128(__v2di)`: the low qword through, the
    /// high qword zeroed.
    Movq128,
    /// The `movnt*` non-temporal stores: an ordinary store in our
    /// lowering, the non-temporal hint dropped.
    MovNt {
        bytes: u8,
    },
    /// `maskmovq`/`maskmovdqu`: the mask-selected bytes of the first
    /// operand stored to `[rdi]` (the third argument).
    MaskMov,
    /// `pt{estz,testc,testnzc}128`: the packed test's flag result as
    /// 0/1 (the `kind` flag combination).
    Ptest {
        kind: PtestKind,
    },
    /// `round{p,s}{s,d}`: round every lane (or lane 0, for the scalar
    /// forms, keeping the destination's other lanes) by the constant
    /// third operand's mode.
    Round {
        ps: bool,
        scalar: bool,
    },
    /// The immediate-mask blends (`pblendw128`, `blendps`,
    /// `blendpd`): lanes selected from the second operand where the
    /// constant mask bit is set.
    BlendImm {
        kind: BlendKind,
    },
    /// The register-mask blends (`pblendvb128`, `blendvps`,
    /// `blendvpd`): the mask's per-lane sign bit selects.
    BlendVar {
        kind: BlendKind,
    },
    /// `dp{p,s}{s,d}`: horizontal dot product; the constant mask
    /// selects the summed products and zeroes result lanes.
    Dp {
        ps: bool,
    },
    /// `insertps128`: one float lane of the second operand inserted
    /// into the first by the constant index, other lanes zeroed per
    /// the constant mask.
    InsertPs,
    /// `phminposuw128`: the minimum unsigned word lane and its index
    /// in lanes 0 and 1.
    PhMinPosUw,
    /// `pmov{s,z}x{bd,bq,bw,wd,wq,dq}128`: the low lanes sign- or
    /// zero-extended from `src_bits` to `dst_bits`.
    PmovExt {
        src_bits: u8,
        dst_bits: u8,
        signed: bool,
    },
    /// `mpsadbw128`: sums of absolute byte differences between the
    /// first operand's groups and the second's, at the constant
    /// per-group offsets in the third operand.
    MpsAdBw,
    /// `movntdqa`: a non-temporal load through the pointer operand,
    /// lowered as an ordinary load (the hint dropped).
    MovNtLoad,
    /// `aesenc128`: one AES encryption round (AddRoundKey,
    /// SubBytes, ShiftRows, MixColumns).
    AesEnc,
    /// `aesdec128`: one AES decryption round.
    AesDec,
    /// `aesenclast128`: the final AES encryption round (no
    /// MixColumns).
    AesEncLast,
    /// `aesdeclast128`: the final AES decryption round.
    AesDecLast,
    /// `aesimc128`: the InvMixColumns transform of a key-schedule
    /// round key.
    AesImc,
    /// `aeskeygenassist128`: round-constant selection from the
    /// constant operand for key expansion.
    AesKeyGenAssist,
    /// A `__builtin_ia32_*` spelling with no catalog row (the AVX
    /// and AVX-512 families `immintrin.h` drags in): checked with a
    /// best-effort result type so system headers parse, and
    /// rejected at lowering if a call ever reaches it.
    OpaqueIntrinsic,
    /// The SSE4.2 string compares (`pcmpistrm/i128` and the
    /// `pcmpestrm/i128` pair with their flag-reading spellings): the
    /// `estr` forms take explicit element counts (arguments 2 and 4),
    /// `m_form` selects the mask result over the index/flag result,
    /// and `flag` the extracted quantity for the non-mask forms.
    PcmpStr {
        estr: bool,
        m_form: bool,
        flag: PcmpFlagSel,
    },
}

/// `__v4sf`, the four-lane `float` vector the SSE1 builtins spell.
fn v4sf() -> Ty {
    Ty::Vector {
        elem: Box::new(Ty::Float),
        len: 4,
    }
}

impl<'a> Sema<'a> {
    /// A GCC x86 `__builtin_ia32_*` call, or `None` when `name` is not
    /// one of the supported spellings.
    pub(super) fn check_ia32(&self, name: &str, args: &[Expr<'a>], interner: &Interner, span: Span) -> Option<Result<CheckedExpr<'a>, CompileError>> {
        let rest = name.strip_prefix("__builtin_ia32_")?;
        // The RAO-INT memory operators are atomic RMWs, so they check
        // into the same `Atomic` nodes as the `__atomic` builtins.
        if let Some(op) = match rest {
            "aadd32" | "aadd64" => Some(RmwOp::Add),
            "aand32" | "aand64" => Some(RmwOp::And),
            "aor32" | "aor64" => Some(RmwOp::Or),
            "axor32" | "axor64" => Some(RmwOp::Xor),
            _ => None,
        } {
            if args.len() != 2 {
                return Some(Err(CompileError::new(format!("`{name}` takes exactly 2 arguments"), span)));
            }
            let checked = self.check_expr(&args[0], interner).and_then(|ptr| {
                let ptr = self.decay_checked(ptr);
                let Ty::Pointer { pointee, .. } = ptr.ty.clone() else {
                    return Err(CompileError::new(format!("`{name}` needs a pointer argument"), ptr.span));
                };
                self.check_expr(&args[1], interner)
                    .and_then(|v| self.convert_for_assignment(&pointee, v, interner))
                    .map(|value| (ptr, value))
            });
            return Some(checked.map(|(ptr, value)| CheckedExpr {
                ty: Ty::Void,
                span,
                kind: CheckedExprKind::Atomic {
                    op: AtomicOp::Rmw { op, fetch: true, sized: None },
                    args: self.alloc_slice([ptr, value]),
                },
            }));
        }
        let (op, params, ret): (Ia32Op, Vec<Ty>, Ty) = match super::builtins::ia32::lookup(rest) {
            Some(row) => (row.op, row.params.iter().map(TySpec::ty).collect(), row.ret.ty()),
            None if rest == "cmpps" || rest == "cmpss" => {
                let ps = name == "cmpps";
                let Ok(checked) = self.check_expr(&args[2], interner) else {
                    return Some(Err(CompileError::new("`cmpss`/`cmpps` predicate must be a constant 0-7", span)));
                };
                let pred = match crate::eval::eval_const(&checked, self, interner) {
                    Some(crate::eval::Value::Int(0)) => CmpPred::Eq,
                    Some(crate::eval::Value::Int(1)) => CmpPred::Lt,
                    Some(crate::eval::Value::Int(2)) => CmpPred::Le,
                    Some(crate::eval::Value::Int(3)) => CmpPred::Unord,
                    Some(crate::eval::Value::Int(4)) => CmpPred::Neq,
                    Some(crate::eval::Value::Int(5)) => CmpPred::Nlt,
                    Some(crate::eval::Value::Int(6)) => CmpPred::Nle,
                    Some(crate::eval::Value::Int(7)) => CmpPred::Ord,
                    _ => return Some(Err(CompileError::new("`cmpss`/`cmpps` predicate must be a constant 0-7", span))),
                };
                (Ia32Op::Cmp { ps, pred }, vec![v4sf(), v4sf()], v4sf())
            }
            None => {
                // No catalog row (the AVX/AVX-512 families that
                // `immintrin.h` includes wholesale): check the
                // arguments and type the result from them so the
                // header parses; lowering rejects the node if a
                // call ever reaches it.
                let checked = args.iter().map(|arg| self.check_expr(arg, interner)).collect::<Result<Vec<_>, _>>();
                return Some(checked.map(|checked_args| {
                    let ret = match checked_args.first().map(|a| &a.ty) {
                        Some(ty) if is_vector(ty) => ty.clone(),
                        Some(Ty::Pointer { pointee, .. }) if is_vector(pointee) => (**pointee).clone(),
                        _ => Ty::Int,
                    };
                    CheckedExpr {
                        ty: ret,
                        span,
                        kind: CheckedExprKind::Ia32 {
                            op: Ia32Op::OpaqueIntrinsic,
                            args: self.alloc_slice(checked_args),
                        },
                    }
                }));
            }
        };
        if args.len() != params.len() {
            return Some(Err(CompileError::new(
                format!("`{name}` takes exactly {} argument{}", params.len(), if params.len() == 1 { "" } else { "s" }),
                span,
            )));
        }
        let checked = args
            .iter()
            .zip(params.iter())
            .map(|(arg, param)| self.check_expr(arg, interner).and_then(|arg| self.convert_ia32_arg(param, arg, interner)))
            .collect::<Result<Vec<_>, _>>();
        Some(checked.map(|args| CheckedExpr {
            ty: ret,
            span,
            kind: CheckedExprKind::Ia32 { op, args: self.alloc_slice(args) },
        }))
    }

    /// Convert one builtin argument. Beyond the ordinary assignment
    /// rules, GNU vector operands retype to the table's spelling when
    /// the sizes agree: the intrinsics pass `__m64`/`__m128`-class
    /// types interchangeably (`__v2si` against `__m64`, `__m128i`
    /// against `__m128`), and the lowering moves the bits whole — the
    /// MMX shapes lower as integers of the vector's size anyway.
    fn convert_ia32_arg(&self, param: &Ty, arg: CheckedExpr<'a>, interner: &Interner) -> Result<CheckedExpr<'a>, CompileError> {
        let same_size_vector_pair =
            |a: &Ty, b: &Ty| (is_vector(a) || is_vector(b)) && !is_complex(a) && !is_complex(b) && self.type_size(a, interner) == self.type_size(b, interner);
        let vector_retype = same_size_vector_pair(param, &arg.ty);
        match self.convert_for_assignment(param, arg.clone(), interner) {
            Ok(converted) => Ok(converted),
            Err(e) => {
                if vector_retype {
                    let CheckedExpr { span, kind, .. } = arg;
                    return Ok(CheckedExpr { ty: param.clone(), span, kind });
                }
                Err(e)
            }
        }
    }
}
