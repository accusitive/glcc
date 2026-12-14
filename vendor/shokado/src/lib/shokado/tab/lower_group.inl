// Groups of lowering passes in the order they are run, and the function that runs each group.
// SKD(name, text, run)
#ifndef SKD
#define SKD(...)
#endif

SKD(RANGES,  "ranges",  skd_lower_ranges)
SKD(HEAPS,   "heaps",   skd_lower_heaps)
SKD(LAYERS,  "layers",  skd_lower_layers)
SKD(CUBES,   "cubes",   skd_lower_cubes)
SKD(DEMOTE,  "demote",  skd_lower_demote)
SKD(KILL,    "kill",    skd_lower_kill)
SKD(INPUTS,  "inputs",  skd_lower_inputs)
SKD(ATOMIC,  "atomic",  skd_lower_atomic)
SKD(SIMD,    "simd",    skd_lower_simd)
SKD(ARITH,   "arith",   skd_lower_arith)
SKD(COLUMNS, "columns", skd_lower_columns)
SKD(SPILL,   "spill",   skd_lower_spill)

#undef SKD
