#include "cmd.h"

#include <skd_ir_verify.h>
#include <skd_math.h>
#include <skd_vm_loader.h>
#include <skd_gen.h>

#define VM_MEMORY (1 << 18)
#define VM_STEPS  100000
#define VM_LEAVES 16

typedef struct VMCase VMCase;

struct VMCase {
	SKDString  name;
	SKDFloat64 args[8];
	SKDFloat64 want[4];
	SKDString  error;
	SKDBool    checked_only;
	SKDLength  memory;
};

static const VMCase VM_CASES[] = {
	{ SKD_STRING_INIT("add"), { 2, 3, 0 }, { 5, 0, 0 } },
	{ SKD_STRING_INIT("odds"), { 10, 0, 0 }, { 9, 0, 0 } },
	{ SKD_STRING_INIT("odds"), { 4, 0, 0 }, { 4, 0, 0 } },
	{ SKD_STRING_INIT("pick"), { 1, 2, 0 }, { 2, 0, 0 } },
	{ SKD_STRING_INIT("pick"), { 5, 2, 0 }, { 1, 0, 0 } },
	{ SKD_STRING_INIT("swap"), { 3, 0, 0 }, { 21, 0, 0 } },
	{ SKD_STRING_INIT("swap"), { 0, 0, 0 }, { 12, 0, 0 } },
	{ SKD_STRING_INIT("lookup"), { 2, 0, 0 }, { 2.5, 0, 0 } },
	{ SKD_STRING_INIT("lookup"), { 4, 0, 0 }, { 0, 0, 0 }, SKD_STRING_INIT("out of range index") },
	{ SKD_STRING_INIT("local"), { 1, 0, 0 }, { 6, 0, 0 } },
	{ SKD_STRING_INIT("local"), { 0, 0, 0 }, { 10, 0, 0 } },
	{ SKD_STRING_INIT("length2"), { 1, 2, 3 }, { 14, 0, 0 } },
	{ SKD_STRING_INIT("both"), { 1.5, 0, 0 }, { 3, 4, 0 } },
	{ SKD_STRING_INIT("make"), { 3, 0, 0 }, { 1.5, 3, 0 } },
	{ SKD_STRING_INIT("divide"), { 7, -2, 0 }, { -3, 0, 0 } },
	{ SKD_STRING_INIT("divide"), { 1, 0, 0 }, { 0, 0, 0 }, SKD_STRING_INIT("division by zero") },
	{ SKD_STRING_INIT("outer"), { 3, 0, 0 }, { 0, 0, 0 }, SKD_STRING_INIT("called from here") },
	{ SKD_STRING_INIT("spin"), { 0, 0, 0 }, { 0, 0, 0 },
	  SKD_STRING_INIT("step limit reached") },
	{ SKD_STRING_INIT("stuck"), { 0, 0, 0 }, { 0, 0, 0 }, SKD_STRING_INIT("endless loop") },
	{ SKD_STRING_INIT("later"), { 3 }, { 0 }, SKD_STRING_INIT("division by zero") },
	{ SKD_STRING_INIT("later"), { 3 }, { 0 }, SKD_STRING_INIT("called from here") },
	{ SKD_STRING_INIT("convert"), { 3.75, 0, 0 }, { 3, 0, 0 } },
	{ SKD_STRING_INIT("convert"), { 300, 0, 0 }, { 0, 0, 0 },
	  SKD_STRING_INIT("out of range conversion") },
	{ SKD_STRING_INIT("bumped"), { 1, 0, 0 }, { 6, 0, 0 } },
	{ SKD_STRING_INIT("fill"), { 2, 0, 0 }, { 0, 0, 0 }, SKD_STRING_INIT("uninitialized read"),
	  true },
	{ SKD_STRING_INIT("stored"), { 2, 0, 0 }, { 6, 0, 0 } },
	{ SKD_STRING_INIT("renamed"), { 7, 0, 0 }, { 1, 7, 0 } },
	{ SKD_STRING_INIT("spread"), { 0, 0, 0 }, { 0, 0, 0 }, SKD_STRING_INIT("uninitialized read"),
	  true },
	{ SKD_STRING_INIT("maybe"), { 1 }, { 6 } },
	{ SKD_STRING_INIT("maybe"), { 0 }, { 0 }, SKD_STRING_INIT("uninitialized read"), true },
	{ SKD_STRING_INIT("carried"), { 3 }, { 6 } },
	{ SKD_STRING_INIT("carried"), { 0 }, { 0 }, SKD_STRING_INIT("uninitialized read"), true },
	{ SKD_STRING_INIT("again"), { 1 }, { 7 } },
	{ SKD_STRING_INIT("again"), { 2 }, { 0 }, SKD_STRING_INIT("uninitialized read"), true },
	{ SKD_STRING_INIT("counted"), { 20 }, { 439 } },
	{ SKD_STRING_INIT("wide"), { 4294967296.0, 4294967297.0 }, { 4831838208.0 } },
	{ SKD_STRING_INIT("scaled"), { 1, 2, 3, 2 }, { 3, 5, 7 } },
	{ SKD_STRING_INIT("doubled"), { 5, 1099511627776.0 }, { 15, 3298534883328.0 } },
	{ SKD_STRING_INIT("half"), { 1.5, 2.25 }, { 3.375 } },
	{ SKD_STRING_INIT("turned"), { 1, 2, 3, 4, 5, 6 }, { 23, 34 } },
	{ SKD_STRING_INIT("at"), { 1, 2, 3, 4, 2 }, { 3 } },
	{ SKD_STRING_INIT("at"), { 1, 2, 3, 4, 4 }, { 0 }, SKD_STRING_INIT("out of range index") },
	{ SKD_STRING_INIT("placed"), { 1, 2, 3, 1 }, { 1, 9, 3 } },
	{ SKD_STRING_INIT("dotted"), { 1, 2, 3, 4, 5, 6 }, { 32 } },
	{ SKD_STRING_INIT("signs"), { -7, 2 }, { -314 } },
	{ SKD_STRING_INIT("narrow"), { 300 }, { 44 } },
	{ SKD_STRING_INIT("widened"), { -3, 200 }, { -2800 } },
	{ SKD_STRING_INIT("reinterpreted"), { -1 }, { 4294967295.0 } },
	{ SKD_STRING_INIT("quantized"), { 0.1 }, { 0.0999755859375 } },
	{ SKD_STRING_INIT("chopped"), { -7.9 }, { -7 } },
	{ SKD_STRING_INIT("spaced"), { 16777217.0 }, { 16777216.0 } },
	{ SKD_STRING_INIT("nested"), { 7 }, { 7, 3 } },
	{ SKD_STRING_INIT("nested"), { -5 }, { -5, -5 } },
	{ SKD_STRING_INIT("add"), { 2, 3, 0 }, { 0, 0, 0 }, SKD_STRING_INIT("out of memory"), false, 48 },
	{ SKD_STRING_INIT("huge"), { 3 }, { 0 }, SKD_STRING_INIT("stack overflow") },
	{ SKD_STRING_INIT("atomics"), { 3 }, { 3, 8, 100, 100 } },
	{ SKD_STRING_INIT("atomic_bits"), { 13 }, { 13, 4, 13, 12 } },
	{ SKD_STRING_INIT("atomic_signs"), { 3 }, { 3, -4, 1.5, 3.75 } },
	{ SKD_STRING_INIT("lanes"), { 5 }, { 5, 0, 2147483647.0, 15 } },
	{ SKD_STRING_INIT("votes"), { 2 }, { 1, 1, 1, 0 } },
	{ SKD_STRING_INIT("votes"), { -3 }, { 0, 0, 0, 0 } },
	{ SKD_STRING_INIT("reals"), { 1.5 }, { 1.5, 1, 1.5, 3 } },
	{ SKD_STRING_INIT("masks"), { 5 }, { 4294967295.0, 4294967290.0, 0, 1 } }
};

static void vm_kinds(const SKDType* type, SKDScalarKind* kinds, SKDLength* count) {
	if (type->kind == SKD_TYPE_KIND_STRUCT || type->kind == SKD_TYPE_KIND_TUPLE) {
		for (SKDLength n = skd_type_length(type), i = 0; i < n; i++) {
			vm_kinds(skd_type_member(type, i), kinds, count);
		}
		return;
	}
	for (SKDLength n = skd_const_count(type), i = 0; i < n; i++) {
		kinds[(*count)++] = skd_type_scalar_of(type).kind;
	}
}

static SKDUint64 vm_value(SKDScalarKind kind, SKDFloat64 x) {
	if (kind == SKD_SCALAR_KIND_FLOAT) {
		return skd_f32_bits((SKDFloat32)x);
	}
	return kind == SKD_SCALAR_KIND_SINT ? (SKDUint64)(SKDSint64)x : (SKDUint64)x;
}

static SKDStatus vm_run(Suite* suite, const SKDIRModule* module, SKDVMLoader* loader,
                        SKDUint32 function, const SKDConst* args, SKDConst* result)
{
	SKDContext* const ctx = &suite->host.context;
	const SKDType* const type = skd_slice_load(module->functions, function)->symbol.type;
	const SKDWords none = { SKD_NULLPTR, 0 };
	SKDWords entries = none;
	SKDIRModule clone;
	skd_ir_module_init(&clone, ctx);
	SKDStatus status = skd_ir_module_clone(&clone, module, ctx);
	if (status == SKD_STATUS_OK) {
		status = skd_vm_loader_compile(loader, &clone, none, &entries, SKD_LOCATION_NONE);
	}
	if (status == SKD_STATUS_OK) {
		const SKDUint32 entry = skd_slice_load(entries, function);
		status = skd_vm_loader_call(loader, entry, type, args, result, VM_STEPS, SKD_LOCATION_NONE);
	}
	skd_ir_module_fini(&clone);
	return status;
}

// Lowered for DXIL, a vector leading_zeros selects between the scalar literal 32 and a vector. Each
// lane takes its own lane of the vector.
static const VMCase VM_LOWERED_CASES[] = {
	{ SKD_STRING_INIT("zeros"), { 1073741824.0, 65536.0 }, { 1, 15 } },
	{ SKD_STRING_INIT("zeros"), { 0, 1 }, { 32, 31 } },
};

static SKDBool vm_case(Suite* suite, const SKDIRModule* module, const VMCase* test, SKDBool checked)
{
	SKDContext* const ctx = &suite->host.context;
	SKDScalarKind kinds[VM_LEAVES];
	SKDUint64 values[VM_LEAVES];
	SKDUint64 outs[VM_LEAVES];
	SKDConst args[3];
	SKDLength count = 0;
	SKDLength at = 0;
	SKDUint32 id = 0;
	const SKDIRFunction* const fn = suite_function(module->functions, test->name, &id);
	if (!fn) {
		return suite_fail(suite, "there is no function '{}' to run", test->name);
	}
	for skd_slice_enumerate(i, skd_type_params(fn->symbol.type)) {
		const SKDType* const type = skd_slice_load(skd_type_params(fn->symbol.type), i);
		const SKDLength first = count;
		vm_kinds(type, kinds, &count);
		for (SKDLength k = first; k < count; k++) {
			values[k] = vm_value(kinds[k], test->args[k]);
		}
		args[i] = skd_agg(SKDConst){ type, { &values[first], count - first } };
	}
	const SKDType* const type = skd_type_result(fn->symbol.type);
	vm_kinds(type, kinds, &at);
	SKDConst result = { type, { outs, at } };
	SKDVMLoader loader;
	const SKDLength mark = skd_vec_length(suite->diagnostics);
	SKDVMOptions vm = skd_vm_default_options();
	vm.memory = test->memory != 0 ? test->memory : VM_MEMORY;
	vm.checked = checked;
	skd_vm_loader_init(&vm, &loader, ctx);
	const SKDStatus status = vm_run(suite, module, &loader, id, args, &result);
	skd_vm_loader_fini(&loader);
	if (skd_string_length(test->error) != 0) {
		const SKDBool heard = status != SKD_STATUS_OK && suite_reported(suite, test->error);
		skd_vec_resize(SKD_NULLPTR, suite->diagnostics, mark);
		return heard || suite_fail(suite, "'{}' did not fail with '{}'", test->name, test->error);
	} else if (status != SKD_STATUS_OK) {
		return suite_fail(suite, "'{}' failed with {}", test->name, skd_status_string(status));
	}
	for (SKDLength i = 0; i < at; i++) {
		if (outs[i] != vm_value(kinds[i], test->want[i])) {
			return suite_fail(suite, "'{}' returned the wrong value in lane {}", test->name, i);
		}
	}
	return true;
}

static SKDBool vm_test(Suite* suite) {
	SKDContext* const ctx = &suite->host.context;
	SuiteModules modules;
	SKDIRModule* module = SKD_NULLPTR;
	suite_modules_init(&modules, ctx);
	const SKDBool built = suite_build(suite, &modules, SKD_STRING("cases/vm.bento"), &module)
		== SKD_STATUS_OK && skd_ir_verify(module, ctx) == SKD_STATUS_OK;
	SKDBool ok = built;
	for (SKDLength n = 2 * SKD_COUNTOF(VM_CASES), i = 0; built && i < n; i++) {
		const VMCase* const test = &VM_CASES[i / 2];
		const SKDBool checked = (i & 1) != 0;
		ok = ((test->checked_only && !checked) || vm_case(suite, module, test, checked)
		  || suite_fail(suite, "case {} went wrong with checking {}", i / 2, checked)) && ok;
	}
	SKDIRModule lowered;
	SKDGenOptions options = skd_gen_default_options();
	options.target = SKD_STRING("dxil");
	skd_ir_module_init(&lowered, ctx);
	const SKDBool made = built && skd_ir_module_clone(&lowered, module, ctx) == SKD_STATUS_OK
		&& skd_gen_lower(&options, &lowered, ctx) == SKD_STATUS_OK;
	ok = (!built || made || suite_fail(suite, "cases/vm.bento could not be lowered for DXIL")) && ok;
	for (SKDLength n = 2 * SKD_COUNTOF(VM_LOWERED_CASES), i = 0; made && i < n; i++) {
		const VMCase* const test = &VM_LOWERED_CASES[i / 2];
		const SKDBool checked = (i & 1) != 0;
		ok = (vm_case(suite, &lowered, test, checked)
		  || suite_fail(suite, "lowered case {} went wrong with checking {}", i / 2, checked)) && ok;
	}
	skd_ir_module_fini(&lowered);
	suite_modules_fini(&modules);
	return ok;
}

const Cmd CMD_VM = { SKD_STRING_INIT("vm"), vm_test };
