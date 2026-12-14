# Security

No Bento source and no Shokado IR image can crash Shokado or Bento, hang them, or run them out of memory without the failure being reported and handled gracefully. Both are meant to be safe on untrusted input.

## Supported versions

Only the current source is supported, built with the default limits in `skd_config.h` and `bto_config.h`, run with the default options, and on a thread with at least 2 MiB of stack.

## Reporting a vulnerability

There's no private channel and no embargo. Report issues in the open on [GitHub Issues](https://github.com/shokado/shokado/issues) and include:

- the input that sets it off,
- the tool and its flags, or the library calls,
- the platform, the compiler, and the build flags,
- what happened, such as the sanitizer report.

## What counts

- Crashes: the process dies with a fatal signal, such as a segmentation fault, a stack overflow, or an integer division by zero.
- Denial of service: running time that grows quadratically or worse with the size of the input, or a loop that never ends.
- Out of memory: failed allocations that crash the compiler or go unreported as `SKD_STATUS_OOM`.
- Anything else that breaks the safety of Shokado or Bento on untrusted input.

Inputs refused for going over a limit are the library working as designed.

## In scope

- Any source given to `bto-c`, the language server, or the library.
- Any bytecode given to a tool or loaded through the library.

## Out of scope

- Misuse of the C API, such as a bad pointer or a module that was never verified.
- Host callbacks that break the contract of an allocator, a file system, or a reporter.
- The JSON protocol of the language server and the command line arguments of the tools.
- Output that a driver or another compiler rejects or mishandles.
- Builds with changed limits or source and runs with raised limits.

Wrong code is not a security issue but still a bug worth reporting.

## Bug bounty

Each issue pays up to $500 USD. **This bounty only applies to the official, non-alpha release**. Inputs that hit the same bug count as one issue and pay whoever reported it first. The full rules are on the [bug bounty](https://shokado.org/bounty.html) page.
