#include "skd_host.h"
#include "skd_opt.h"

static void print_stat(SKDString name, SKDUint64 count) {
	SKDStream* const err = host_stderr();
	skd_stream_print(err, name);
	skd_stream_print_repeat(err, ' ', skd_string_length(name) < 8 ? 8 - skd_string_length(name) : 0);
	skd_fmt(err, " {}\n", count);
}

static SKDStatus optimize(Host* host, SKDIRModule* module) {
	const SKDString output = skd_slice_data(host->output) ? host->output : host->paths[0];
	SKDOptStats stats;
	SKDStatus status = skd_opt(SKD_NULLPTR, module, &stats, &host->context);
	if (status == SKD_STATUS_OK) {
		status = bytecode_write(host, module, output);
	}
	if (status == SKD_STATUS_OK) {
		const SKDLength counts[SKD_OPT_PASSES] = {
			stats.dce, stats.dse, stats.rle, stats.cse, stats.mem2reg, stats.fold, stats.algebra,
			stats.inlined, stats.sroa, stats.narrow, stats.ifconv, stats.invert, stats.bits
		};
		SKDUint64 total = 0;
		for (SKDUint32 i = 0; i < SKD_OPT_PASSES; i++) {
			print_stat(skd_opt_name(i), counts[i]);
			total += counts[i];
		}
		print_stat(SKD_STRING("total"), total);
	}
	return status;
}

int main(int argc, char** argv) {
	return host_main(argc, argv, SKD_STRING("skd-opt"), optimize);
}
