#include "skd_host.h"

static SKDStatus strip(Host* host, SKDIRModule* module) {
	skd_ir_strip(module);
	const SKDString output = skd_slice_data(host->output) ? host->output : host->paths[0];
	return bytecode_write(host, module, output);
}

int main(int argc, char** argv) {
	return host_main(argc, argv, SKD_STRING("skd-strip"), strip);
}
