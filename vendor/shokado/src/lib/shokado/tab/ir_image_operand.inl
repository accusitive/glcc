// SKD(name, bit, operands, kind, lanes, elements, constant, dimensions)
#ifndef SKD
#define SKD(...)
#endif

SKD(BIAS,    0x01, 1, FLOAT, 1,           0, 0, ALL)
SKD(LEVEL,   0x02, 1, FLOAT, 1,           0, 0, ALL)
SKD(GRAD,    0x04, 2, FLOAT, COORDINATES, 0, 0, ALL)
SKD(OFFSET,  0x08, 1, SINT,  COORDINATES, 0, 1, D(D1) | D(D2) | D(D3))
SKD(OFFSETS, 0x20, 1, SINT,  COORDINATES, 4, 1, D(D2))
SKD(CLAMP,   0x80, 1, FLOAT, 1,           0, 0, ALL)

#undef SKD
