use super::*;

mod scalar;
mod system;
mod mmx;
mod sse1;
mod sse2;
mod packed_int;
mod platform;
mod helpers;

impl<'s, 'i> Lowerer<'s, 'i> {
    /// Lower a GCC x86 `__builtin_ia32_*` call. Pure MIR where the
    /// instruction set allows (`bsr` off `clz`, the rotates off
    /// shifts and masks, carry/borrow off comparisons, the count
    /// builtins off `clz`/`ctz`); inline asm where MIR has no opcode
    /// (the SSE4.2 CRC-32C step, `rdtsc`/`rdtscp`/`rdpmc`, BMI2
    /// `pdep`/`pext`, the CET shadow-stack and cache-management
    /// instructions). 64-bit results read the whole `rax`, which the
    /// hardware zero-extends when a template writes `eax`/`edx`.
    ///
    /// This match only routes each operation to its family module; the
    /// operand order and emitted MIR live with the family.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_ia32(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        op: &fe::check::Ia32Op,
        args: &[fe::check::CheckedExpr],
        fe_ty: &fe::parse::Ty,
    ) -> mir::Value {
        match op {
            fe::check::Ia32Op::Sfence => self.lower_ia32_scalar(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::NoOperand { .. } => self.lower_ia32_scalar(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Bsr32 | fe::check::Ia32Op::Bsr64 => self.lower_ia32_scalar(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Rol8
            | fe::check::Ia32Op::Rol16
            | fe::check::Ia32Op::Ror8
            | fe::check::Ia32Op::Ror16 => self.lower_ia32_scalar(
                module, func, frame, funcs, externs, globals, op, args, fe_ty,
            ),
            fe::check::Ia32Op::AddCarry { .. } => self.lower_ia32_scalar(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Sbb { .. } => self.lower_ia32_scalar(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Tzcnt { .. } | fe::check::Ia32Op::Lzcnt { .. } => self.lower_ia32_scalar(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Bextr { .. } => self.lower_ia32_scalar(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Bzhi { .. } => self.lower_ia32_scalar(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Pdep { .. } | fe::check::Ia32Op::Pext { .. } => self.lower_ia32_scalar(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Rdtsc => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Rdtscp => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Rdpmc => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Xgetbv => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Crc32 { .. } => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Clzero => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::DirectStore { .. } => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Movdir64b => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::XSave { .. } => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::XSetBv => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Xbegin => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Testui => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Senduipi => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Xtest => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Rdpid => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::FsBase { .. } => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Hreset => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::URdMsr => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::UWrMsr => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::PtWrite { .. } => self.lower_ia32_system(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::MmxOp { .. } => self.lower_ia32_mmx(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::MmxShift { .. } => self.lower_ia32_mmx(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::VecInit { .. } => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::VecInitV2Si => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::VecExtV2Si => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::SsBin { .. } => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::SqrtPs => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::SqrtSs => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::RcpSs { .. } => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::PsBin { .. } => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::PsBitwise { .. } => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::RcpPs { .. } => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Cmp { .. } => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Comi { .. } => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::MovSs => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::CvtSi2Ss { .. } => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::CvtSs2Si { .. } => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::CvtPs2Pi { .. } => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::CvtPi2Ps => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::MovLhPs => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::MovHlPs => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::UnpckPs { .. } => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::LoadHalfPs { .. } => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::StoreHalfPs { .. } => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::ShufPs => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::AddSub { .. } => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::HBin { .. } => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::MovDup { .. } => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Lddqu => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::MovmskPs => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Ldmxcsr => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Stmxcsr => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Pextrw => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Pinsrw => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Pmovmskb => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Pshufw => self.lower_ia32_sse1(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::SdBin { .. } => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::PdBin { .. } => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::CmpPd { .. } => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::SqrtPd => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::SqrtSd => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::ShufPd => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::UnpckPd { .. } => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::LoadHalfPd { .. } => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::StoreHalfPd { .. } => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::MovSd => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::CvtSd2Ss => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::CvtSs2Sd => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::CvtSi2Sd { .. } => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::CvtSd2Si { .. } => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::CvtPd2Ps => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::CvtPs2Pd => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::CvtPd2Dq { .. } => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::CvtPd2Pi { .. } => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::CvtPi2Pd => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::CvtInt2Float { .. } => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::CvtFloat2Int { .. } => self.lower_ia32_sse2(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Vec128Bin { .. } => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Vec128Sat { .. } => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Vec128Shift { .. } => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Vec128Cmp { .. } => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Vec128MinMax { .. } => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Vec128Avg => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Vec128Pack { .. } => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Vec128Mul { .. } => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Vec128Madd => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Vec128MullDq => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Vec128Sad => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Vec128Unpck { .. } => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Vec128Shuf { .. } => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::VecExtV4Si => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Vec128Sqrt => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::ConvertVector => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::NtStore => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Undef => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::VecByteShift { .. } => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Pmovmskb128 => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Movq128 => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::MovNt { .. } => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::MaskMov => self.lower_ia32_packed_int(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::UMonitor => self.lower_ia32_platform(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::UWait { .. } => self.lower_ia32_platform(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::ReadFlags { .. } => self.lower_ia32_platform(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::WriteFlags { .. } => self.lower_ia32_platform(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::RdSsp { .. } => self.lower_ia32_platform(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::IncSsp { .. } => self.lower_ia32_platform(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::RstorSsp | fe::check::Ia32Op::ClrSsbsy => self.lower_ia32_platform(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Wrss { .. } => self.lower_ia32_platform(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::CacheOp { .. } => self.lower_ia32_platform(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::EnqCmd { .. } => self.lower_ia32_platform(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Llwpcb => self.lower_ia32_platform(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Slwpcb => self.lower_ia32_platform(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Monitor { .. } => self.lower_ia32_platform(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Mwait { .. } => self.lower_ia32_platform(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Rdpkru => self.lower_ia32_platform(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::RdStep { .. } => self.lower_ia32_platform(module, func, frame, funcs, externs, globals, op, args, fe_ty),
            fe::check::Ia32Op::Wrpkru => self.lower_ia32_platform(module, func, frame, funcs, externs, globals, op, args, fe_ty),
        }
    }
}
