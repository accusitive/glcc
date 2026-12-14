// SKD(name, text)
#ifndef SKD
#define SKD(...)
#endif

SKD(OK,            "ok")
SKD(OOM,           "out of memory")
SKD(IO,            "input or output error")
SKD(EOS,           "end of stream")
SKD(NOT_FOUND,     "not found")
SKD(INVALID,       "invalid argument")
SKD(UNSUPPORTED,   "unsupported")
SKD(UNIMPLEMENTED, "unimplemented")
SKD(LEX,           "lexical error")
SKD(PARSE,         "syntax error")
SKD(SEMA,          "semantic error")
SKD(LINK,          "link error")
SKD(GEN,           "code generation error")

#undef SKD
