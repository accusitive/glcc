// SKD(name, group, implicit)
#ifndef SKD
#define SKD(...)
#endif

SKD(IDOT,         ARITH,   0)  // Integer dot products as a multiply and a sum of the lanes
SKD(POWI,         ARITH,   0)  // Integer powers as square-and-multiply
SKD(CLASSIFY,     ARITH,   0)  // isfinite and isnormal from isnan, isinf, and abs
SKD(REDUCE,       ARITH,   0)  // any and all as a chain over the lanes
SKD(CLAMP,        ARITH,   0)  // clamp as min and max
SKD(SIGN,         ARITH,   0)  // sign of floats as comparisons and selects
SKD(ISIGN,        ARITH,   0)  // sign of integers as comparisons and selects
SKD(IABS,         ARITH,   0)  // abs of integers as the max of the value and its negation
SKD(POW,          ARITH,   0)  // pow as exp2 of log2
SKD(EXP,          ARITH,   0)  // exp as exp2
SKD(LOG,          ARITH,   0)  // log as log2 with a constant
SKD(ATAN2,        ARITH,   0)  // atan2 as atan of the quotient and a select for each quadrant
SKD(HYPERBOLIC,   ARITH,   0)  // asinh, acosh, and atanh as logarithms
SKD(LDEXP,        ARITH,   0)  // ldexp as a product with exp2 of the exponent
SKD(LENGTH,       ARITH,   0)  // length as the square root of a dot product
SKD(NORMALIZE,    ARITH,   0)  // normalize as a product with the reciprocal square root of a dot product
SKD(CROSS,        ARITH,   0)  // Cross products as shuffles, products, and a difference
SKD(SMOOTHSTEP,   ARITH,   0)  // smoothstep as min, max, and a polynomial
SKD(REFLECT,      ARITH,   0)  // reflect as a dot product, products, and a difference
SKD(DISTANCE,     ARITH,   0)  // distance as the length of a difference
SKD(FACEFORWARD,  ARITH,   0)  // faceforward as a dot product, a comparison, and a select
SKD(REFRACT,      ARITH,   0)  // refract as a dot product, products, a square root, and a select
SKD(DETERMINANT,  ARITH,   0)  // Determinants as cofactor expansions along the first vector
SKD(INVERSE,      ARITH,   0)  // Inverses as the adjugate times the reciprocal of the determinant
SKD(MIX,          ARITH,   0)  // mix as a difference, a product, and a sum
SKD(STEP,         ARITH,   0)  // step as a comparison and a select
SKD(IREM,         ARITH,   0)  // Signed remainders as a quotient, a product, and a difference
SKD(FREM,         ARITH,   0)  // Float remainders as a truncated quotient, a product, and a difference
SKD(ANGLES,       ARITH,   0)  // radians and degrees as products with a constant
SKD(SATURATE,     ARITH,   0)  // saturate as a clamp to 0 and 1
SKD(DECIMAL,      ARITH,   0)  // log10 and exp10 as log2 and exp2 with a constant
SKD(PI,           ARITH,   0)  // sinpi, cospi, and tanpi as products with pi
SKD(SINCOS,       ARITH,   0)  // sincos as a sin and a cos
SKD(NEXTAFTER,    ARITH,   0)  // nextafter as integer steps on the bits
SKD(ILOGB,        ARITH,   0)  // ilogb from the exponent field, or from leading zeros of a subnormal
SKD(MODF,         ARITH,   0)  // modf as a truncation and a difference that keeps the sign of x
SKD(FREXP,        ARITH,   0)  // frexp as ilogb and ldexp
SKD(TRINARY,      ARITH,   0)  // min3, max3, and median3 as chains of min and max
SKD(NANS,         ARITH,   0)  // Float min3, max3, and median3 as chains outside nonans blocks, where AMD_shader_trinary_minmax leaves NaN undefined
SKD(NARROW,       ARITH,   0)  // Saturating, absdiff, and halving ops at 8 bits and min3, max3, and median3 outside 32, which GLSL extensions lack
SKD(WIDTHS,       ARITH,   0)  // Bit counts, reversals, and bit fields outside 32 bits through 32 bits or shifts and masks
SKD(FINDWIDTHS,   ARITH,   0)  // 8-, 16-, and 64-bit findLSB and findMSB through 32 bits
SKD(CARRIES,      ARITH,   0)  // Add with carry and subtract with borrow as wrapping ops and unsigned compares
SKD(EXTENDED,     ARITH,   0)  // 8-, 16-, and 64-bit add with carry, subtract with borrow, and extended multiplies
SKD(ZEROS,        ARITH,   0)  // 8- and 16-bit leading and trailing zero counts through 32 bits
SKD(LEADING,      ARITH,   0)  // 32-bit leading zero counts from findMSB
SKD(LEADING64,    ARITH,   0)  // 64-bit leading zero counts from findMSB
SKD(TRAILING,     ARITH,   0)  // 32-bit trailing zero counts from findLSB and a select
SKD(TRAILING64,   ARITH,   0)  // 64-bit trailing zero counts from findLSB and a select
SKD(UNSIGNED,     ARITH,   0)  // Carries, borrows, and zero counts of signed lanes on unsigned ones
SKD(FINDLSB,      ARITH,   0)  // findLSB from trailing zero counts and a select
SKD(FINDMSB,      ARITH,   0)  // findMSB from leading zero counts
SKD(ROTATE,       ARITH,   0)  // Rotates as two shifts and an or
SKD(SATURATING,   ARITH,   0)  // Saturating adds and subtracts as wrapping ones and selects
SKD(MADSAT,       ARITH,   0)  // Saturating multiply-adds from extended multiplies and carries
SKD(ABSDIFF,      ARITH,   0)  // absdiff as max minus min
SKD(HALVING,      ARITH,   0)  // hadd and rhadd as ands, ors, xors, and a shift
SKD(MULHI,        ARITH,   0)  // mulhi and madhi from the high half of an extended multiply
SKD(MUL24,        ARITH,   0)  // mul24 and mad24 as plain multiplies
SKD(MAD,          ARITH,   0)  // Integer multiply-adds as a multiply and an add
SKD(FINENESS,     ARITH,   0)  // Fine and coarse derivatives as plain ones
SKD(FWIDTH,       ARITH,   0)  // fwidth as the sum of the absolute derivatives
SKD(NORMS,        ARITH,   0)  // 4x8 and 2x16 normalized packing as clamps, scales, shifts, and masks
SKD(PACKS,        ARITH,   0)  // Unsigned 10a2 and 565 packing like the 2x16 ones, and sRGB through unorm4x8
SKD(SNORMS,       ARITH,   0)  // Signed 10a2 packing like the 2x16 ones
SKD(PACK8,        ARITH,   0)  // 8-bit packing and unpacking as clamps, shifts, and masks
SKD(HALF,         ARITH,   0)  // Single half conversions through packHalf2x16 and unpackHalf2x16
SKD(HALFBITS,     ARITH,   0)  // Half conversions as float conversions and bit casts
SKD(HALVES,       ARITH,   0)  // packHalf2x16 and unpackHalf2x16 as single half conversions
SKD(DOTS,         ARITH,   0)  // Packed byte dot products as idot of unpacked lanes and an add
SKD(HALFDOT,      ARITH,   0)  // Half dot products accumulated in floats as conversions, a dot, and an add
SKD(MSAD,         ARITH,   0)  // msad as masked absdiff of unpacked lanes and a sum
SKD(NURI,         ARITH,   0)  // Non-uniform resource indices as the index, on targets that mark none
SKD(ATOMICLOAD,   ATOMIC,  0)  // Atomic loads as atomic ors of zero, or atomic adds of -0.0 on floats
SKD(ATOMICSTORE,  ATOMIC,  0)  // Atomic stores as atomic exchanges
SKD(ATOMICSUB,    ATOMIC,  0)  // Atomic subtractions as atomic adds of the negated value
SKD(SIMDROTATE,   SIMD,    0)  // Simdgroup rotations as shuffles from the lane the rotation reads
SKD(SIMDSHUFFLES, SIMD,    0)  // Shuffles by xor, up, and down as shuffles from the lane they read
SKD(SIMDBALLOTS,  SIMD,    0)  // Ballot bits, inverse ballots, and the lowest and highest set lanes from the words of the ballot
SKD(SIMDCOUNTS,   SIMD,    0)  // Ballot counts of values not made by a ballot in the same block as bit counts of the words
SKD(SIMDPREFIX,   SIMD,    0)  // Inclusive sums, products, and ballot counts as exclusive ones combined with the value of the lane
SKD(SIMDLOGICAL,  SIMD,    0)  // Simdgroup ands, ors, and xors of bools as counts of a ballot
SKD(SIMDCLUSTERS, SIMD,    0)  // Clustered simdgroup operations as a loop of shuffles over the lanes
SKD(SIMDSCANS,    SIMD,    0)  // Inclusive and exclusive minimums, maximums, ands, ors, and xors as a loop of shuffles over the lanes
SKD(SIMDWIDE,     SIMD,    0)  // Sums, products, minimums, and maximums of 64-bit integers as a loop of shuffles over the lanes
SKD(SIMDEQUAL,    SIMD,    0)  // All-equal votes as an all vote of a comparison with the value of the first active lane
SKD(SIMDMASKS,    SIMD,    0)  // Lane masks as the bits below the lane, the lane after it, or the size
SKD(SIMDGROUPS,   SIMD,    2)  // Simdgroup ids and counts from a counter in workgroup memory
SKD(SPILL,        SPILL,   0)  // Arrays and matrices indexed at run time through a local
SKD(COLUMNS,      COLUMNS, 0)  // Matrix arithmetic and conversions as one vector operation per column
SKD(PRODUCTS,     COLUMNS, 0)  // Matrix products, transposes, and scalings as vector operations
SKD(HEAPS,        HEAPS,   0)  // Heap structs as arithmetic on their starting slot and slots converted to handles
SKD(LAYERS,       LAYERS,  0)  // Single layers as one more coordinate lane of the layered image
SKD(CUBES,        CUBES,   0)  // Cube images as 2D images with a layer per face
SKD(DEMOTE,       DEMOTE,  1)  // demote as a flag, guarded writes, and a kill at the end of the entry point
SKD(KILL,         KILL,    1)  // kill as a demote and returns back through every caller
SKD(RANGES,       RANGES,  0)  // member and rank as comparisons, masks, and searches of tables
SKD(BASEVERTEX,   INPUTS,  0)  // Vertex indices counted from the base vertex of the draw
SKD(BASEINSTANCE, INPUTS,  0)  // Instance indices counted from the base instance of the draw
SKD(POINTCOORD,   INPUTS,  0)  // Point coordinates as the center of the single pixel a point covers
SKD(ZEROSIZE,     INPUTS,  0)  // Values of structs with no data erased, with the parameters that pass them

#undef SKD
