// SKD(name, text, kind, bits, ctype, glsl, vec, subgroup, msl, mtl, dxil)
#ifndef SKD
#define SKD(...)
#endif

SKD(B32, b32, BOOL,  32, SKDBool,    "bool",      "b",   NONE,             "bool",   53, 1)
SKD(B8,  b8,  BOOL,  8,  SKDBool,    "uint8_t",   "u8",  SUBGROUP_INT8,    "bool",   53, 1)
SKD(B16, b16, BOOL,  16, SKDBool,    "uint16_t",  "u16", SUBGROUP_INT16,   "ushort", 41, 1)
SKD(I8,  i8,  SINT,  8,  SKDSint8,   "int8_t",    "i8",  SUBGROUP_INT8,    "char",   45, 0)
SKD(I16, i16, SINT,  16, SKDSint16,  "int16_t",   "i16", SUBGROUP_INT16,   "short",  37, 2)
SKD(I32, i32, SINT,  32, SKDSint32,  "int",       "i",   NONE,             "int",    29, 4)
SKD(I64, i64, SINT,  64, SKDSint64,  "int64_t",   "i64", SUBGROUP_INT64,   "long",   81, 6)
SKD(U8,  u8,  UINT,  8,  SKDUint8,   "uint8_t",   "u8",  SUBGROUP_INT8,    "uchar",  49, 0)
SKD(U16, u16, UINT,  16, SKDUint16,  "uint16_t",  "u16", SUBGROUP_INT16,   "ushort", 41, 3)
SKD(U32, u32, UINT,  32, SKDUint32,  "uint",      "u",   NONE,             "uint",   33, 5)
SKD(U64, u64, UINT,  64, SKDUint64,  "uint64_t",  "u64", SUBGROUP_INT64,   "ulong",  85, 7)
SKD(F16, f16, FLOAT, 16, SKDFloat32, "float16_t", "f16", SUBGROUP_FLOAT16, "half",   16, 8)
SKD(F32, f32, FLOAT, 32, SKDFloat32, "float",     "",    NONE,             "float",  3,  9)

#undef SKD
