#include "skd_host.h"
#include "skd_ir_verify.h"
#include "skd_link.h"

int main(int argc, char** argv) {
	Host host;
	SKDIRModule modules[HOST_LIMIT];
	const SKDIRModule* given[HOST_LIMIT];
	host_init(&host);
	const HostOption opts[] = {
		HOST_OPTION_OUTPUT(&host),
		HOST_OPTION_PROFILE(&host)
	};
	const HostCLI cli = {
		SKD_STRING("skd-link"), SKD_STRING("file.sbc..."), opts, SKD_COUNTOF(opts), 1, HOST_LIMIT,
		host.paths, &host.n_paths
	};
	if (!host_parse_options(&cli, argc, argv)) {
		host_fini(&host);
		return 2;
	}
	const SKDLength count = host.n_paths;
	const SKDString output = skd_slice_data(host.output) ? host.output : host.paths[0];
	SKDIRModule linked;
	SKDBool has_linked = false;
	SKDStatus status = SKD_STATUS_OK;
	SKDLength read = 0;
	for (; status == SKD_STATUS_OK && read < count; read++) {
		given[read] = &modules[read];
		status = bytecode_read(&host, host.paths[read], &modules[read]);
	}
	if (status == SKD_STATUS_OK) {
		SKDLinkOptions link = skd_link_default_options();
		link.modules = skd_agg(SKDIRModules){ given, count };
		host.file = skd_string_make(SKD_NULLPTR, 0);
		status = skd_link(&link, &linked, &host.context);
		has_linked = true;
	}
	if (status == SKD_STATUS_OK) {
		status = skd_ir_verify(&linked, &host.context);
	}
	if (status == SKD_STATUS_OK) {
		status = bytecode_write(&host, &linked, output);
	}
	if (has_linked) {
		skd_ir_module_fini(&linked);
	}
	for (SKDLength i = 0; i < read; i++) {
		skd_ir_module_fini(&modules[i]);
	}
	return host_exit(&host, status);
}
