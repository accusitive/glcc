// SKD(op, ...)
// Rules grouped by root opcode for static indexing in skd_opt_algebra.c.
#ifndef SKD
#define SKD(...)
#endif

SKD(IADD,
	R(ANY,        IMM,       1, OP(IADD, A, N(0)),                                                 A,                                                       0)
	R(O(IMUL),    O(IMUL),   3, OP(IADD, OP(IMUL, A, B), OP(IMUL, A, C)),                          OP(IMUL, A, OP(IADD, B, C)),                             0)
	R(O(ISHL),    O(ISHL),   1, OP(IADD, OP(ISHL, B, A), OP(ISHL, C, A)),                          OP(ISHL, OP(IADD, B, C), A),                             0)
	R(ANY,        O(INEG),   1, OP(IADD, A, OP(INEG, B)),                                          OP(ISUB, A, B),                                          0))
SKD(FADD,
	R(ANY,        IMM,       1, IF(NSZ, FADD, A, F(P0)),                                           OP(FCANONICALIZE, A),                                    0)
	R(ANY,        IMM,       1, OP(FADD, A, F(N0)),                                                OP(FCANONICALIZE, A),                                    0)
	R(O(SELECT),  IMM,       1, OP(FADD, B2F(A), F(P0)),                                           B2F(A),                                                  0)
	R(O(FMUL),    O(FMUL),   3, OP(FADD, OP(FMUL, A, B), OP(FMUL, A, C)),                          OP(FMUL, A, OP(FADD, B, C)),                             INEXACT)
	R(ANY,        O(FNEG),   1, OP(FADD, A, OP(FNEG, B)),                                          OP(FSUB, A, B),                                          0)
	R(O(FMUL),    ANY,       2, OP(FADD, IF(ONCE, FMUL, IS(SAME, 0), IS(SAME, 1)), IS(SAME, 2)),   OP(FMA, A, B, C),                                        CONTRACT))
SKD(ISUB,
	R(ANY,        IMM,       0, OP(ISUB, A, N(0)),                                                 A,                                                       0)
	R(ANY,        ANY,       0, OP(ISUB, A, A),                                                    N(0),                                                    0)
	R(IMM,        ANY,       0, OP(ISUB, N(0), A),                                                 OP(INEG, A),                                             0)
	R(ANY,        O(INEG),   0, OP(ISUB, A, OP(INEG, B)),                                          OP(IADD, A, B),                                          0))
SKD(FSUB,
	R(ANY,        O(FNEG),   0, OP(FSUB, A, OP(FNEG, B)),                                          OP(FADD, A, B),                                          0)
	R(ANY,        IMM,       0, OP(FSUB, A, F(P0)),                                                A,                                                       0)
	R(ANY,        IMM,       0, OP(FSUB, A, F(N0)),                                                A,                                                       NOSIGNEDZERO)
	R(IMM,        ANY,       0, OP(FSUB, F(P0), A),                                                OP(FNEG, A),                                             NOSIGNEDZERO)
	R(ANY,        ANY,       0, OP(FSUB, A, A),                                                    F(P0),                                                   NONANS | NOINFS)
	R(O(FMUL),    ANY,       1, OP(FSUB, IF(ONCE, FMUL, IS(SAME, 0), IS(SAME, 1)), IS(SAME, 2)),   OP(FMA, A, B, OP(FNEG, C)),                              CONTRACT)
	R(ANY,        O(FMUL),   1, OP(FSUB, IS(SAME, 2), IF(ONCE, FMUL, IS(SAME, 0), IS(SAME, 1))),   OP(FMA, OP(FNEG, A), B, C),                              CONTRACT))
SKD(IMUL,
	R(ANY,        IMM,       1, OP(IMUL, A, N(1)),                                                 A,                                                       0)
	R(ANY,        IMM,       1, OP(IMUL, A, N(0)),                                                 N(0),                                                    0)
	R(ANY,        IMM,       1, OP(IMUL, A, N(-1)),                                                OP(INEG, A),                                             0)
	R(O(INEG),    O(INEG),   1, OP(IMUL, OP(INEG, A), OP(INEG, B)),                                OP(IMUL, A, B),                                          0))
SKD(FMUL,
	R(O(FSIGN),   O(FFLOOR), 2, OP(FMUL, OP(FSIGN, A), OP(FFLOOR, OP(FADD, OP(FABS, A), F(H)))),   OP(FTRUNC, OP(FADD, A, OP(FMUL, OP(FSIGN, A), F(H)))),   0)
	R(O(FNEG),    O(FNEG),   1, OP(FMUL, OP(FNEG, A), OP(FNEG, B)),                                OP(FMUL, A, B),                                          0)
	R(ANY,        IMM,       1, OP(FMUL, A, F(P1)),                                                A,                                                       0)
	R(ANY,        IMM,       1, OP(FMUL, A, F(N1)),                                                OP(FNEG, A),                                             0)
	R(ANY,        IMM,       1, OP(FMUL, A, F(P0)),                                                F(P0),                                                   NONANS | NOINFS | NOSIGNEDZERO))
SKD(IDIV,
	R(ANY,        IMM,       0, OP(IDIV, A, N(1)),                                                 A,                                                       0)
	R(ANY,        IMM,       0, OP(IDIV, A, N(-1)),                                                OP(INEG, A),                                             0)
	SPLIT(IDIV))
SKD(UDIV,
	R(ANY,        IMM,       0, OP(UDIV, A, N(1)),                                                 A,                                                       0)
	SPLIT(UDIV))
SKD(FDIV,
	R(O(FNEG),    O(FNEG),   0, OP(FDIV, OP(FNEG, A), OP(FNEG, B)),                                OP(FDIV, A, B),                                          0)
	R(ANY,        IMM,       0, OP(FDIV, A, F(P1)),                                                A,                                                       0)
	R(ANY,        IMM,       0, OP(FDIV, A, F(N1)),                                                OP(FNEG, A),                                             0)
	R(ANY,        ANY,       0, OP(FDIV, A, A),                                                    F(P1),                                                   NONANS | NOINFS))
SKD(IREM,
	R(ANY,        IMM,       0, OP(IREM, A, N(1)),                                                 N(0),                                                    0)
	R(ANY,        IMM,       0, OP(IREM, A, N(-1)),                                                N(0),                                                    0)
	SPLIT(IREM))
SKD(UREM,
	R(ANY,        IMM,       0, OP(UREM, A, N(1)),                                                 N(0),                                                    0)
	SPLIT(UREM))
SKD(INEG,
	R(O(INEG),    ANY,       0, OP(INEG, OP(INEG, A)),                                             A,                                                       0))
SKD(FNEG,
	R(O(FNEG),    ANY,       0, OP(FNEG, OP(FNEG, A)),                                             OP(FCANONICALIZE, A),                                    0)
	R(O(FMUL),    ANY,       1, OP(FNEG, IF(ONCE, FMUL, A, IS(CONSTANT, 1))),                      OP(FMUL, A, OP(FNEG, B)),                                0))
SKD(FCANONICALIZE,
	R(ANY,        ANY,       0, OP(FCANONICALIZE, IS(CANONICAL, 0)),                               A,                                                       0))
SKD(FABS,
	R(O(FNEG),    ANY,       0, OP(FABS, OP(FNEG, A)),                                             OP(FABS, A),                                             0)
	R(O(CONVERT), ANY,       0, OP(FABS, LET(1, IF(U2F, CONVERT, A))),                             B,                                                       0)
	R(O(FABS),    ANY,       0, OP(FABS, LET(1, OP(FABS, A))),                                     B,                                                       0))
SKD(IABS,
	R(O(IABS),    ANY,       0, OP(IABS, OP(IABS, A)),                                             OP(IABS, A),                                             0)
	R(O(INEG),    ANY,       0, OP(IABS, OP(INEG, A)),                                             OP(IABS, A),                                             0))
SKD(FSIGN,
	R(O(FSIGN),   ANY,       0, OP(FSIGN, LET(1, OP(FSIGN, A))),                                   B,                                                       0))
SKD(FFLOOR,
	R(O(FFLOOR),  ANY,       0, OP(FFLOOR, LET(1, OP(FFLOOR, A))),                                 B,                                                       0)
	R(O(FTRUNC),  ANY,       0, OP(FFLOOR, LET(1, OP(FTRUNC, A))),                                 B,                                                       0))
SKD(FTRUNC,
	R(O(FTRUNC),  ANY,       0, OP(FTRUNC, LET(1, OP(FTRUNC, A))),                                 B,                                                       0)
	R(O(FFLOOR),  ANY,       0, OP(FTRUNC, LET(1, OP(FFLOOR, A))),                                 B,                                                       0))
SKD(BAND,
	R(O(BAND),    O(BAND),   3, OP(BAND, LET(3, OP(BAND, A, B)), IF(ONCE, BAND, A, C)),            OP(BAND, D, C),                                          0)
	R(O(BOR),     O(BOR),    3, OP(BAND, IF(ONCE, BOR, A, B), IF(ONCE, BOR, A, C)),                OP(BOR, A, OP(BAND, B, C)),                              0)
	R(O(BAND),    O(BOR),    3, OP(BAND, LET(3, OP(BAND, A, B)), OP(BOR, A, C)),                   D,                                                       0) // (a & b) & (a | c) -> b & a
	R(ANY,        ANY,       1, OP(BAND, A, A),                                                    A,                                                       0)
	R(ANY,        IMM,       1, OP(BAND, A, N(-1)),                                                A,                                                       0)
	R(ANY,        IMM,       1, OP(BAND, A, N(0)),                                                 N(0),                                                    0)
	R(ANY,        O(BNOT),   1, OP(BAND, A, OP(BNOT, A)),                                          N(0),                                                    0)
	R(ANY,        O(BOR),    2, OP(BAND, A, OP(BOR, A, B)),                                        A,                                                       0)
	R(O(BNOT),    O(BNOT),   1, OP(BAND, IF(ONCE, BNOT, A), IF(ONCE, BNOT, B)),                    OP(BNOT, OP(BOR, A, B)),                                 0))
SKD(BOR,
	R(O(BOR),     O(BOR),    3, OP(BOR, LET(3, OP(BOR, A, B)), IF(ONCE, BOR, A, C)),               OP(BOR, D, C),                                           0)
	R(O(BAND),    O(BAND),   3, OP(BOR, IF(ONCE, BAND, A, B), IF(ONCE, BAND, A, C)),               OP(BAND, A, OP(BOR, B, C)),                              0)
	R(O(BAND),    O(BOR),    3, OP(BOR, OP(BAND, A, B), LET(3, OP(BOR, A, C))),                    D,                                                       0) // (a & b) | (a | c) -> a | c
	R(ANY,        ANY,       1, OP(BOR, A, A),                                                     A,                                                       0)
	R(ANY,        IMM,       1, OP(BOR, A, N(0)),                                                  A,                                                       0)
	R(ANY,        IMM,       1, OP(BOR, A, N(-1)),                                                 N(-1),                                                   0)
	R(ANY,        O(BNOT),   1, OP(BOR, A, OP(BNOT, A)),                                           N(-1),                                                   0)
	R(ANY,        O(BAND),   2, OP(BOR, A, OP(BAND, A, B)),                                        A,                                                       0)
	R(O(BNOT),    O(BNOT),   1, OP(BOR, IF(ONCE, BNOT, A), IF(ONCE, BNOT, B)),                     OP(BNOT, OP(BAND, A, B)),                                0))
SKD(BXOR,
	R(ANY,        IMM,       1, OP(BXOR, A, N(0)),                                                 A,                                                       0)
	R(ANY,        ANY,       1, OP(BXOR, A, A),                                                    N(0),                                                    0)
	R(ANY,        O(BNOT),   1, OP(BXOR, A, OP(BNOT, A)),                                          N(-1),                                                   0)
	R(ANY,        IMM,       1, OP(BXOR, A, N(-1)),                                                OP(BNOT, A),                                             0)
	R(O(BNOT),    O(BNOT),   1, OP(BXOR, OP(BNOT, A), OP(BNOT, B)),                                OP(BXOR, A, B),                                          0))
SKD(BNOT,
	R(O(BNOT),    ANY,       0, OP(BNOT, OP(BNOT, A)),                                             A,                                                       0))
SKD(ISHL,
	R(ANY,        IMM,       0, OP(ISHL, A, N(0)),                                                 A,                                                       0)
	R(IMM,        ANY,       0, OP(ISHL, N(0), A),                                                 N(0),                                                    0))
SKD(ISHR,
	R(ANY,        IMM,       0, OP(ISHR, A, N(0)),                                                 A,                                                       0)
	R(IMM,        ANY,       0, OP(ISHR, N(0), A),                                                 N(0),                                                    0)
	R(IMM,        ANY,       0, OP(ISHR, N(-1), A),                                                N(-1),                                                   0))
SKD(USHR,
	R(ANY,        IMM,       0, OP(USHR, A, N(0)),                                                 A,                                                       0)
	R(IMM,        ANY,       0, OP(USHR, N(0), A),                                                 N(0),                                                    0))
SKD(LAND,
	R(ANY,        ANY,       1, OP(LAND, A, A),                                                    A,                                                       0)
	R(O(FEQ),     O(FNE),    3, OP(LAND, OP(FEQ, A, B), OP(FNE, A, B)),                            N(0),                                                    0)
	R(O(FLT),     O(FLT),    1, OP(LAND, OP(FLT, A, B), OP(FLT, B, A)),                            N(0),                                                    0)
	R(O(IEQ),     O(INE),    3, OP(LAND, OP(IEQ, A, B), OP(INE, A, B)),                            N(0),                                                    0)
	R(O(BEQ),     O(BNE),    3, OP(LAND, OP(BEQ, A, B), OP(BNE, A, B)),                            N(0),                                                    0)
	R(O(ILT),     O(ILT),    1, OP(LAND, OP(ILT, A, B), OP(ILT, B, A)),                            N(0),                                                    0)
	R(O(ULT),     O(ULT),    1, OP(LAND, OP(ULT, A, B), OP(ULT, B, A)),                            N(0),                                                    0)
	R(O(LNOT),    O(LNOT),   1, OP(LAND, IF(ONCE, LNOT, A), IF(ONCE, LNOT, B)),                    OP(LNOT, OP(LOR, A, B)),                                 0))
SKD(LOR,
	R(ANY,        ANY,       1, OP(LOR, A, A),                                                     A,                                                       0)
	R(O(LNOT),    O(LNOT),   1, OP(LOR, IF(ONCE, LNOT, A), IF(ONCE, LNOT, B)),                     OP(LNOT, OP(LAND, A, B)),                                0))
SKD(BFI,
	R(ANY,        ANY,       0, OP(BFI, A, B, C, N(0)),                                            A,                                                       0)
	R(ANY,        ANY,       0, OP(BFI, A, B, N(0), IS(WIDTH, 2)),                                 B,                                                       0)
	R(ANY,        ANY,       0, OP(BFI, A, A, N(0), B),                                            A,                                                       0)
	R(ANY,        O(UBFE),   0, OP(BFI, A, OP(UBFE, A, B, C), B, C),                               A,                                                       0)
	R(ANY,        O(IBFE),   0, OP(BFI, A, OP(IBFE, A, B, C), B, C),                               A,                                                       0))
SKD(IBFE,
	R(ANY,        IMM,       0, OP(IBFE, A, N(0), IS(WIDTH, 1)),                                   A,                                                       0)
	R(ANY,        ANY,       0, OP(IBFE, A, B, N(0)),                                              N(0),                                                    0)
	R(IMM,        ANY,       0, OP(IBFE, N(0), A, B),                                              N(0),                                                    0)
	R(IMM,        ANY,       0, OP(IBFE, N(-1), A, IS(NONZERO, 1)),                                N(-1),                                                   0)
	R(O(BFI),     ANY,       0, OP(IBFE, OP(BFI, A, B, C, D), C, D),                               OP(IBFE, B, N(0), D),                                    0))
SKD(UBFE,
	R(ANY,        IMM,       0, OP(UBFE, A, N(0), IS(WIDTH, 1)),                                   A,                                                       0)
	R(ANY,        ANY,       0, OP(UBFE, A, B, N(0)),                                              N(0),                                                    0)
	R(IMM,        ANY,       0, OP(UBFE, N(0), A, B),                                              N(0),                                                    0)
	R(O(BFI),     ANY,       0, OP(UBFE, OP(BFI, A, B, C, D), C, D),                               OP(UBFE, B, N(0), D),                                    0))
SKD(ISNAN,
	R(ANY,        ANY,       0, OP(ISNAN, A),                                                      N(0),                                                    NONANS))
SKD(ISINF,
	R(ANY,        ANY,       0, OP(ISINF, A),                                                      N(0),                                                    NOINFS))
SKD(ISFINITE,
	R(ANY,        ANY,       0, OP(ISFINITE, A),                                                   N(1),                                                    NONANS | NOINFS)
	R(ANY,        ANY,       0, OP(ISFINITE, A),                                                   OP(LNOT, OP(ISINF, A)),                                  NONANS)
	R(ANY,        ANY,       0, OP(ISFINITE, A),                                                   OP(LNOT, OP(ISNAN, A)),                                  NOINFS))
SKD(SIMDSHUFFLE,
	R(ANY,        ANY,       0, OP(SIMDSHUFFLE, A, IS(CONSTANT, 1)),                               OP(SIMDBROADCAST, A, B), 0))
SKD(BEQ,
	CHOOSE(BEQ)
	R(ANY,        O(LNOT),   1, OP(BEQ, A, OP(LNOT, A)),                                           N(0),                                                    0)
	R(ANY,        ANY,       1, OP(BEQ, A, A),                                                     N(1),                                                    0)
	R(ANY,        IMM,       1, OP(BEQ, A, N(1)),                                                  A,                                                       0))
SKD(BNE,
	CHOOSE(BNE)
	R(ANY,        O(LNOT),   1, OP(BNE, A, OP(LNOT, A)),                                           N(1),                                                    0)
	R(ANY,        ANY,       1, OP(BNE, A, A),                                                     N(0),                                                    0)
	R(ANY,        IMM,       1, OP(BNE, A, N(0)),                                                  A,                                                       0))
SKD(SELECT,
	R(ANY,        ANY,       0, OP(SELECT, A, B, B),                                               B,                                                       0)
	R(O(LNOT),    ANY,       0, OP(SELECT, OP(LNOT, A), B, C),                                     OP(SELECT, A, C, B),                                     0)
	R(ANY,        IMM,       0, IF(BOOL, SELECT, A, N(1), N(0)),                                   A,                                                       0)
	PICK(ILT,  IMIN, IMAX, 0)
	PICK(ILEQ, IMIN, IMAX, 0)
	PICK(IGT,  IMAX, IMIN, 0)
	PICK(IGEQ, IMAX, IMIN, 0)
	PICK(ULT,  UMIN, UMAX, 0)
	PICK(ULEQ, UMIN, UMAX, 0)
	PICK(UGT,  UMAX, UMIN, 0)
	PICK(UGEQ, UMAX, UMIN, 0)
	PICK(FLT,  FMIN, FMAX, NONANS | NOSIGNEDZERO)
	PICK(FLEQ, FMIN, FMAX, NONANS | NOSIGNEDZERO)
	PICK(FGT,  FMAX, FMIN, NONANS | NOSIGNEDZERO)
	PICK(FGEQ, FMAX, FMIN, NONANS | NOSIGNEDZERO))
SKD(LNOT,
	R(O(LNOT),    ANY,       0, OP(LNOT, OP(LNOT, A)),                                             A,                                                       0)
	FLIP(IEQ,  INE,  0)
	FLIP(BEQ,  BNE,  0)
	FLIP(FEQ,  FNE,  0)
	FLIP(ILT,  IGEQ, 0)
	FLIP(ILEQ, IGT,  0)
	FLIP(ULT,  UGEQ, 0)
	FLIP(ULEQ, UGT,  0)
	FLIP(FLT,  FGEQ, NONANS)
	FLIP(FLEQ, FGT,  NONANS)
	NUMBERS(FLT,  FGEQ)
	NUMBERS(FLEQ, FGT))
SKD(IEQ,  COMPARE(IEQ,  1, 0))
SKD(INE,  COMPARE(INE,  0, 0))
SKD(FEQ,  COMPARE(FEQ,  1, NONANS))
SKD(FNE,  COMPARE(FNE,  0, NONANS))
SKD(ILT,  COMPARE(ILT,  0, 0))
SKD(ILEQ, COMPARE(ILEQ, 1, 0))
SKD(IGT,  COMPARE(IGT,  0, 0))
SKD(IGEQ, COMPARE(IGEQ, 1, 0))
SKD(ULT,  COMPARE(ULT,  0, 0))
SKD(ULEQ, COMPARE(ULEQ, 1, 0))
SKD(UGT,  COMPARE(UGT,  0, 0))
SKD(UGEQ, COMPARE(UGEQ, 1, 0))
SKD(FLT,  COMPARE(FLT,  0, NONANS))
SKD(FLEQ, COMPARE(FLEQ, 1, NONANS))
SKD(FGT,  COMPARE(FGT,  0, NONANS))
SKD(FGEQ, COMPARE(FGEQ, 1, NONANS))
SKD(IMIN, EXTREMUM(IMIN, IMAX))
SKD(IMAX, EXTREMUM(IMAX, IMIN))
SKD(UMIN, EXTREMUM(UMIN, UMAX))
SKD(UMAX, EXTREMUM(UMAX, UMIN))
SKD(FMIN, IDEM(FMIN))
SKD(FMAX, IDEM(FMAX))

#undef SKD
