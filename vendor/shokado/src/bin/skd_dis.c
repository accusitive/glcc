#include "skd_host.h"

static SKDStatus disassemble(Host* host, SKDIRModule* module) {
	SKDString derived = skd_string_make(SKD_NULLPTR, 0);
	SKDFileStream out;
	if (!skd_slice_data(host->output)
	 && !host_alloc_output_name(host->paths[0], SKD_STRING(".sbc"), SKD_STRING(".sll"), &derived))
	{
		skd_raise(&host->context, SKD_STATUS_OOM);
		return SKD_STATUS_OOM;
	}
	const SKDString output = skd_slice_data(host->output) ? host->output : derived;
	SKDStatus status = host_open(host, output, &out);
	if (status == SKD_STATUS_OK) {
		skd_ir_print(&out.stream, module);
		status = host_close(host, output, &out);
	}
	host_free_string(derived);
	return status;
}

int main(int argc, char** argv) {
	return host_main(argc, argv, SKD_STRING("skd-dis"), disassemble);
}
