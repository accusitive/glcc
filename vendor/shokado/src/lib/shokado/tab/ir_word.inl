// SKD(name, fits, low, high, forbidden, problem)
#ifndef SKD
#define SKD(...)
#endif

SKD(VALUE,       ANY,   0,                           0,                         0,                         "")
SKD(LITERAL,     ANY,   0,                           0,                         0,                         "")
SKD(BLOCK,       ANY,   0,                           0,                         0,                         "")
SKD(TARGET,      ANY,   0,                           0,                         0,                         "")
SKD(EDGE,        ANY,   0,                           0,                         0,                         "")
SKD(OPERATOR,    ANY,   0,                           0,                         0,                         "")
SKD(IMAGE,       ANY,   0,                           0,                         0,                         "")
SKD(GLOBAL,      ID,    0,                           0,                         0,                         "refers to a global that doesn't exist")
SKD(FUNCTION,    ID,    0,                           0,                         0,                         "calls a function that doesn't exist")
SKD(CALLEE,      ID,    0,                           0,                         0,                         "calls a function that doesn't exist")
SKD(NAMED,       ID,    0,                           0,                         0,                         "names a type that doesn't exist")
SKD(CONTEXT,     RANGE, 0,                           SKD_IR_CONTEXT_COUNT - 1,  0,                         "reads a context parameter that doesn't exist")
SKD(EXECUTION,   RANGE, SKD_IR_SCOPE_WORKGROUP,      SKD_IR_SCOPE_SIMDGROUP,    0,                         "has an execution scope that doesn't exist")
SKD(SCOPE,       RANGE, SKD_IR_SCOPE_DISPATCH,       SKD_IR_SCOPE_SIMDGROUP,    0,                         "has a memory scope that doesn't exist")
SKD(SCAN,        RANGE, SKD_IR_SCAN_REDUCE,          SKD_IR_SCAN_EXCLUSIVE,     0,                         "has a scan that doesn't exist")
SKD(DIRECTION,   RANGE, SKD_IR_DIRECTION_HORIZONTAL, SKD_IR_DIRECTION_DIAGONAL, 0,                         "has a direction that doesn't exist")
SKD(CLUSTER,     POWER, 1,                           SKD_IR_CLUSTER_LIMIT,      0,                         "has a cluster size that isn't a supported power of two")
SKD(ORDER,       ORDER, 0,                           0,                         0,                         "has memory semantics that don't exist")
SKD(LOAD_ORDER,  ORDER, 0,                           0,                         SKD_IR_SEMANTICS_RELEASES, "has memory semantics a load can't have")
SKD(STORE_ORDER, ORDER, 0,                           0,                         SKD_IR_SEMANTICS_ACQUIRES, "has memory semantics a store can't have")
SKD(FENCE_ORDER, ORDER, 1,                           0,                         0,                         "has memory semantics a fence can't have")

#undef SKD
