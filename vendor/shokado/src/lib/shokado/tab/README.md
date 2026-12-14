# Tables

Tabulated data of the library, included as X-macros. Every file is one table with a row per line written as `SKD(...)`, or as `BTO(...)` in the tables of Bento in `src/lib/bento/tab`. The comment at the top of each file lists the columns. Include sites define the letter of the table to take what they need from the rows and end the parameter list with `...` when they read only the first columns:

```c
static const SKDString SKD_IR_STAGES[] = {
#define SKD(name, text, ...) SKD_STRING_INIT(text),
#include "tab/ir_stage.inl"
};
```

Every table defaults its letter to nothing and `#undef`s it at the end. Tables have no include guards and are included only with a plain `#include "tab/name.inl"` line, the form `tools/unified.py` splices into `bento.h`. Rows may run past the column limit.
