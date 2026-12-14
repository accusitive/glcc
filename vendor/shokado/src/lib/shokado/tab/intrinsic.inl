// Compile-time functions the compiler answers itself, named by [[intrinsic(n)]] on a body-less
// const fn.
// SKD(name, text)
#ifndef SKD
#define SKD(...)
#endif

SKD(NONE,     "none")
SKD(SIZE_OF,  "size_of")  // Bytes a type takes in storage memory
SKD(ALIGN_OF, "align_of") // Alignment of a type in storage memory
SKD(COUNT_OF, "count_of") // Elements an index reaches: lanes, columns, array elements, table entries

#undef SKD
