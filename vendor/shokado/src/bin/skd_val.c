#include "skd_host.h"

static int usage(void) {
	return host_print_usage(SKD_STRING("usage: skd-val file.sbc...\n"));
}

int main(int argc, char** argv) {
	Host host;
	SKDBool valid = true;
	SKDBool standard = false;
	if (argc < 2) {
		return usage();
	}
	for (int n = argc, i = 1; i < n; i++) {
		const SKDString arg = host_string(argv[i]);
		if (skd_string_equal(arg, SKD_STRING("-h")) || skd_string_equal(arg, SKD_STRING("--help"))) {
			return usage();
		} else if (skd_string_at(arg, 0) == '-' && skd_string_length(arg) > 1) {
			skd_fmt(host_stderr(), "{}: unknown option\n", arg);
			return 2;
		} else if (host_is_stdio(arg) && standard) {
			skd_stream_print(host_stderr(), SKD_STRING("-: stdin can only be read once\n"));
			return 2;
		}
		standard = standard || host_is_stdio(arg);
	}
	host_init(&host);
	for (int n = argc, i = 1; i < n; i++) {
		SKDIRModule module;
		valid = bytecode_read(&host, host_string(argv[i]), &module) == SKD_STATUS_OK && valid;
		skd_ir_module_fini(&module);
	}
	host_fini(&host);
	return valid ? 0 : 1;
}
