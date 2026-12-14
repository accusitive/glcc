// Shader models DXIL is written for, with the size in bytes of the runtime information in the
// pipeline state validation part, whether a workgroup limit can be written, and the lowerings
// added to or dropped from the DXIL set.
// SKD(name, minor, runtime, limits, missing, native)
#ifndef SKD
#define SKD(...)
#endif

SKD("sm6.9",  9,  52, false, NONE, NONE)       // PSVRuntimeInfo3
SKD("sm6.10", 10, 60, true,  NONE, SIMDGROUPS) // PSVRuntimeInfo4 and native simdgroup ids and counts

#undef SKD
