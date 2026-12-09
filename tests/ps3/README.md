# ps3 native-backend tests

`smoke.c` exercises the PS3 (CellOS Lv-2) flavor of the big-endian
PowerPC64 native backend under `qemu-ppc64`: the ILP32 data model
(4-byte `long`/pointers, `long double` == `double`, signed `char`,
unsigned-short `wchar_t`, 4-byte `va_list`), unified parameter slots,
aggregate passing (right-justified ≤8-byte aggregates, multi-
doubleword chunks, hidden-pointer returns), old-style variadic
arguments including small aggregates, function pointers through
8-byte descriptors, and 64-bit division via libgcc helpers.

Run it with:

```sh
cargo build
bash tests/ps3/run.sh
```

Reuses `../ppc64/entry.s` and the minimally extended
`../ppc64/link.py` (PS3 objects are detected by `EI_OSABI` 0x66 and
their descriptors are read as 32-bit code words). End-to-end runs on
real PS3 software (Sony `ppu-lv2-ld` link, `make_fself`, RPCS3) are
documented in `docs/ps3.md`.
