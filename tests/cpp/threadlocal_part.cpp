// Definitions for the extern thread_local variables declared in
// threadlocal.cpp: one constant-initialized, one dynamically.
thread_local int ext_tl = 30;

static int compute2() { return 55; }
thread_local int dyn_ext = compute2();
