#ifndef SKD_VM_LOADER_H
#define SKD_VM_LOADER_H

#include "skd_vm.h"
#include "skd_arena.h"

SKD_EXTERN_C_BEGIN

// VM images are loaded and run without checks. They must come from Shokado in the same process, not
// from outside input.
typedef struct SKDVMOptions SKDVMOptions;
typedef struct SKDVMLoader  SKDVMLoader;

struct SKDVMOptions {
	SKDLength   memory;  // size of the VM address space in bytes, holding code, globals, and stack
	SKDBool     checked; // track initialized bytes and fault on reads from uninitialized memory
	SKDIRLocate locate;  // maps IR source locations to diagnostics when reporting VM faults
};

struct SKDVMLoader {
	SKDContext*         ctx;
	SKDArena            arena;
	SKDVM               vm;
	SKDIRLocate         locate;
	SKDLength           memory;
	SKDBool             checked;
	SKDUint64           image_end;
	SKDVec(SKDUint32)   line_starts;
	SKDVec(SKDLocation) line_locations;
};

SKD_API SKDVMOptions skd_vm_default_options(void);
void skd_vm_loader_init(const SKDVMOptions* options, SKDVMLoader* loader, SKDContext* ctx);
void skd_vm_loader_fini(SKDVMLoader* loader);
// Generate a module as VM code and load it. The entry of each function is stored in 'entries' and
// is valid while the loader is.
SKDStatus skd_vm_loader_compile(SKDVMLoader* loader, SKDIRModule* module, SKDWords externs,
                                SKDWords* entries, SKDLocation from);
SKDStatus skd_vm_loader_call(SKDVMLoader* loader, SKDUint32 entry, const SKDType* type,
                             const SKDConst* args, SKDConst* result, SKDUint64 steps,
                             SKDLocation from);

SKD_EXTERN_C_END

#endif
