// SKD(name, dimensions, coordinates, sizes, layer_lane, layered, multisampled, flat, sparse, fetch)
#ifndef SKD
#define SKD(...)
#endif

SKD(NONE, 0, 0, 0, 0, 0, 0, 0, 0, 0)
SKD(D1,   1, 1, 1, 1, 1, 0, 0, 0, 1)
SKD(D2,   2, 2, 2, 1, 1, 1, 1, 1, 1)
SKD(D3,   3, 3, 3, 1, 0, 0, 0, 1, 1)
SKD(CUBE, 6, 3, 2, 0, 1, 0, 1, 1, 0)

#undef SKD
