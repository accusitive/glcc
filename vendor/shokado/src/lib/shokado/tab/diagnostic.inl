// SKD(name, text, lsp)
#ifndef SKD
#define SKD(...)
#endif

SKD(ERROR,   "error",   1)
SKD(WARNING, "warning", 2)
SKD(REMARK,  "remark",  3)
SKD(HELP,    "help",    4)
SKD(NOTE,    "note",    3)

#undef SKD
