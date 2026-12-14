// SKD(name, text, selector, llvm, dxil, spirv)
#ifndef SKD
#define SKD(...)
#endif

SKD(ALLOWREASSOC,   "allowreassoc",   "Reassoc",       0x80, 0x00, 0x20000)
SKD(ALLOWCONTRACT,  "allowcontract",  "Contract",      0x20, 0x00, 0x10000)
SKD(ALLOWTRANSFORM, "allowtransform", "Transform",     0x10, 0x10, 0x40008)
SKD(NONANS,         "nonans",         "NoNaNs",        0x02, 0x02, 0x00001)
SKD(NOINFS,         "noinfs",         "NoInfs",        0x04, 0x04, 0x00002)
SKD(NOSIGNEDZERO,   "nosignedzero",   "NoSignedZeros", 0x08, 0x08, 0x00004)

#undef SKD
