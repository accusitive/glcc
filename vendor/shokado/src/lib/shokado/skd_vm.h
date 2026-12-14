#ifndef SKD_VM_H
#define SKD_VM_H

#include "skd_ir.h"
#include "skd_const.h"

SKD_EXTERN_C_BEGIN

#define SKD_VM_TRACE 32
#define SKD_VM_TYPES 6

typedef SKDUint32            SKDVMFaults;
typedef struct SKDVM         SKDVM;
typedef struct SKDVMSnapshot SKDVMSnapshot;
typedef struct SKDVMHeader   SKDVMHeader;

enum SKDVMFault {
#define SKD(name, text) SKD_VM_FAULT_##name,
#include "tab/vm_fault.inl"
};

#define SKD_VM_FAULT(name) (1u << SKD_VM_FAULT_##name)
#define SKD_VM_FAULTS_UNDEFINED (~SKD_VM_FAULT(UNSPECIFIED))

#define SKD_VM_FAMILY_SLOTS_INT   16
#define SKD_VM_FAMILY_SLOTS_BOOL  12
#define SKD_VM_FAMILY_SLOTS_FLOAT 8

#define SKD_VM_ENUM_FIXED(name, f)    SKD_VM_OP_##name,
#define SKD_VM_ENUM_CHECKED(name, f)  SKD_VM_OP_##name,
#define SKD_VM_ENUM_WIDTHS(name, f) \
	SKD_VM_OP_##name, SKD_VM_OP_##name##_LAST = SKD_VM_OP_##name + 4,
#define SKD_VM_ENUM_SCALARS(name, f) \
	SKD_VM_OP_##name, SKD_VM_OP_##name##_LAST = SKD_VM_OP_##name + 3,
#define SKD_VM_ENUM_SPLATS(name, f) \
	SKD_VM_OP_##name, SKD_VM_OP_##name##_LAST = SKD_VM_OP_##name + 11,
#define SKD_VM_ENUM_LANES(name, f) \
	SKD_VM_OP_##name, SKD_VM_OP_##name##_LAST = SKD_VM_OP_##name + SKD_VM_FAMILY_SLOTS_##f - 1,
#define SKD_VM_ENUM_SCALE             SKD_VM_ENUM_LANES
#define SKD_VM_ENUM_REDUCE            SKD_VM_ENUM_LANES
#define SKD_VM_ENUM_ALIAS(name, f)
#define SKD_VM_ENUM_CONVERTS(name, f) \
	SKD_VM_OP_##name, SKD_VM_OP_##name##_LAST = SKD_VM_OP_##name + 52 * 4 - 1,

enum SKDVMOpcode {
#define SKD(name, lower, slots, family, ...) SKD_VM_ENUM_##slots(name, family)
#include "tab/vm.inl"
	SKD_VM_OP_COUNT
};

struct SKDVMSnapshot {
	SKDUint64 ip;
	SKDUint64 sp;
	SKDUint64 power;
	SKDUint64 left;
	SKDUint64 witness;
	SKDUint8  stack[SKD_VM_SNAPSHOT];
};

struct SKDVM {
	SKDBytes         memory;
	SKDBitset        initialized;
	const SKDUint32* from;
	SKDUint8*        sp;
	SKDUint8*        fp;
	SKDUint64        lr;
	SKDUint64        index;
	SKDUint64        steps;
	SKDUint64        stack_limit;
	SKDUint32        faults;
	SKDUint32        frames;
	SKDUint32        unchecked;
	SKDUint32        trace[SKD_VM_TRACE];
	SKDStatus        status;
	SKDBool          escaped;
	SKDVMSnapshot    snapshot;
};

struct SKDVMHeader {
	SKDUint64 image;
	SKDUint64 rodata;
	SKDUint64 origin;
	SKDUint64 functions;
	SKDUint64 lines;
};

typedef void (*SKDVMProduct)(SKDUint32 dims, void* out, const void* left, const void* right);
typedef SKDVMFaults (*SKDVMKernel)(SKDUint32 fast, void* out, const void* a, const void* b,
                                   const void* c, const void* d);

extern const SKDVMKernel SKD_VM_KERNELS[SKD_VM_OP_COUNT];
extern const SKDVMProduct SKD_VM_PRODUCTS[2];

void skd_vm_init(SKDVM* vm, SKDBytes memory, SKDBitset initialized, SKDUint64 steps);
SKDStatus skd_vm_run(SKDVM* vm, SKDUint64 entry);
SKDString skd_vm_fault_text(SKDVMFaults faults);
SKDUint32 skd_vm_kernel(SKDIROpcode opcode);

SKDBool skd_vm_load_value(const SKDVM* vm, const SKDType* type, const SKDUint8* at,
                          SKDUint64* values, SKDLength* i);

SKD_INLINE SKDUint32 skd_vm_type(SKDScalarType scalar) {
	return skd_ctz(scalar.bits) - (scalar.kind == SKD_SCALAR_KIND_FLOAT ? 0 : 3);
}

SKD_INLINE SKDUint32 skd_vm_family_type(SKDScalarType scalar) {
	return skd_ctz(scalar.bits) - (scalar.kind == SKD_SCALAR_KIND_FLOAT ? 4 : 3);
}

SKD_INLINE SKDUint32 skd_vm_kernel_of(SKDIROpcode opcode, SKDScalarType scalar) {
	return skd_vm_kernel(opcode) + skd_vm_family_type(scalar) * 4;
}

// Map (from, to) onto the 52 packed conversion slots (4 lanes each) laid out by SKD_VM_CONVERTS:
//   0..11:  int widens   (6 pairs x {zext, sext})
//   12..17: int narrows  (6 pairs, sign-independent)
//   18..33: int->float   (4 int widths x 2 float widths x {uitofp, sitofp})
//   34..49: float->int   (2 float widths x 4 int widths x {fptoui, fptosi})
//   50..51: float->float (f16->f32, f32->f16)
SKD_INLINE SKDUint32 skd_vm_convert(SKDScalarType from, SKDScalarType to) {
	const SKDUint32 x = skd_vm_type(from);
	const SKDUint32 y = skd_vm_type(to);
	if (x == y) {
		return SKD_VM_OP_ILLEGAL;
	}
	const SKDUint32 INTS = 4;
	const SKDUint32 WIDENS = 0;
	const SKDUint32 NARROWS = 12;
	const SKDUint32 TO_FLOAT = 18;
	const SKDUint32 TO_INT = 34;
	const SKDUint32 FLOATS = 50;
	const SKDScalarKind kind = from.kind == SKD_SCALAR_KIND_FLOAT ? to.kind : from.kind;
	const SKDUint32 sign = kind == SKD_SCALAR_KIND_SINT;
	SKDUint32 slot = 0;
	if (x < INTS && y < INTS && x < y) {
		const SKDUint32 row = x * (7 - x) / 2;
		const SKDUint32 pair = row + (y - x - 1);
		slot = WIDENS + pair * 2 + sign;
	} else if (x < INTS && y < INTS) {
		const SKDUint32 row = x * (x - 1) / 2;
		slot = NARROWS + row + y;
	} else if (x < INTS) {
		const SKDUint32 pair = x * 2 + (y - INTS);
		slot = TO_FLOAT + pair * 2 + sign;
	} else if (y < INTS) {
		const SKDUint32 pair = (x - INTS) * INTS + y;
		slot = TO_INT + pair * 2 + sign;
	} else {
		slot = FLOATS + (x - INTS);
	}
	return SKD_VM_OP_CONVERT + slot * 4;
}

SKD_INLINE SKDUint32 skd_vm_dims(SKDUint32 rows, SKDUint32 inner, SKDUint32 cols, SKDUint32 left,
                                 SKDUint32 right, SKDUint32 out)
{
	return rows | inner << 4 | cols << 8 | left << 12 | right << 16 | out << 20;
}

SKD_INLINE SKDUint64 skd_vm_signature_frame(const SKDType* signature, SKDUint32* params,
                                            SKDUint32* results)
{
	const SKDTypes inputs = skd_type_params(signature);
	const SKDTypes outputs = skd_type_results(signature);
	SKDUint64 at = 0;
	for skd_slice_enumerate(i, inputs) {
		const SKDUint32 offset = skd_type_place(skd_slice_load(inputs, i), &at);
		if (params) {
			params[i] = offset;
		}
	}
	for skd_slice_enumerate(i, outputs) {
		const SKDUint32 offset = skd_type_place(skd_slice_load(outputs, i), &at);
		if (results) {
			results[i] = offset;
		}
	}
	return SKD_ALIGN(at, 16);
}

SKD_EXTERN_C_END

#endif
