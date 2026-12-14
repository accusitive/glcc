// SKD(name, text)
#ifndef SKD
#define SKD(...)
#endif

SKD(DCE,     "dce")     // Aggressive dead code elimination, by mark and sweep
SKD(DSE,     "dse")     // Dead store elimination
SKD(RLE,     "rle")     // Redundant load elimination, with store-to-load forwarding
SKD(CSE,     "cse")     // Common subexpression elimination
SKD(MEM2REG, "mem2reg") // Promotion of locals to SSA values
SKD(FOLD,    "fold")    // Constant folding without algebraic simplification
SKD(ALGEBRA, "algebra") // Algebraic simplification, under the fast-math flags of each block
SKD(INLINE,  "inline")  // Inlining of every call to a function with a body
SKD(SROA,    "sroa")    // Scalar replacement of aggregates, in values
SKD(NARROW,  "narrow")  // Load narrowing
SKD(IFCONV,  "ifconv")  // If-conversion, with speculation of what the arms compute
SKD(INVERT,  "invert")  // Loop inversion, into a guarded loop that tests at the bottom
SKD(BITS,    "bits")    // Demanded bits, with operations on bits nothing reads bypassed

#undef SKD
