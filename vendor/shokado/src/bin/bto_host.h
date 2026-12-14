#ifndef BTO_HOST_H
#define BTO_HOST_H

#include "skd_host.h"
#include "bto_compile.h"

SKD_EXTERN_C_BEGIN

typedef struct HostImports HostImports;

struct HostImports {
	SKDString   paths[HOST_LIMIT]; // searched in order, '.' first, then program
	SKDLength   n_paths;
	SKDString   program;           // directory of the program, or empty
	SKDIRModule modules[HOST_LIMIT];
	SKDLength   n_modules;
};

void host_imports_init(HostImports* imports);
void host_imports_fini(HostImports* imports);
SKDBool host_add_search_path(HostImports* imports, SKDString path);
SKDStatus host_parse(Host* host, HostImports* imports, SKDString source, BTOAST* ast,
                     const SKDEvalOptions* eval);

SKD_EXTERN_C_END

#endif
