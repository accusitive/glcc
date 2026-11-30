# ppc64 native-backend tests

`smoke.c` exercises the big-endian PowerPC64 native backend end to end
under `qemu-ppc64`: integer and float arithmetic, calls (including stack
arguments), recursion, aggregates by value and by pointer, varargs,
switches, function pointers, globals, conversions, division, and
memcpy/memset.

Run it with:

```sh
cargo build
bash tests/ppc64/run.sh
```

Needs `clang` with the PowerPC backend (for `entry.s`), `python3`, and
`qemu-ppc64`. The script skips cleanly if a tool is missing.

## Why `link.py` exists

The backend emits big-endian ELFv1 objects: functions have descriptors
in `.opd`, and a call relocation against a function symbol resolves
through the descriptor's entry word. Neither LLVM's `lld` nor `mold`
implements those ELFv1 descriptor semantics, so `link.py` is a small
test-only linker for the relocation set the backend emits
(`REL24`, `REL32`, `ADDR32`, `ADDR64`, `ADDR16_HA`, `ADDR16_LO`). It
produces a single `PT_LOAD` executable and points the entry at `_start`.
